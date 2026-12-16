# weitsicht-webcam-fetcher

Webcam-**Sicht-Verifikation** für Weitsicht (SPEC §10, Phase 2). Prüft an
Panorama-Livecams, ob bekannte **ferne Referenzpunkte** (Gipfel/Orte) sichtbar
sind, und leitet daraus eine **gemessene Mindest-Fernsicht** ab („sichtbar bis
≥ X km") — echte Ground-Truth neben dem Modell-Score, fürs UI und später zur
Kalibrierung.

Separates Repo (wie hail-/kenda-/forecast-Fetcher), weil Bild-CV eigene
Abhängigkeiten hat und in GitHub Actions läuft, nicht auf Infomaniak.

## Ansatz: manuelle Referenzpunkte (W3)

Der ursprüngliche Plan (automatisches Skyline-Matching, W1/W2) wurde **verworfen**
— Horizont-Erkennung ohne DEM war zu fragil und zeigte Gipfel an, wohin die
Kamera gar nicht blickt. Stattdessen jetzt:

1. **Mensch markiert** im Weitsicht-Admin (`admin/calibrate.php`) pro Cam beliebig
   viele Referenzpunkte: klickt im Panorama auf einen Gipfel/Ort und wählt ihn aus
   dem Katalog (Distanz automatisch via haversine) — nur real sichtbare Punkte.
2. **Worker misst** laufend: holt pro Cam das aktuelle Bild und prüft an jedem
   Referenz-Pixel den lokalen Kontrast (ferner Punkt gegen Dunst = niedriger
   Kontrast). Sichtbar/nicht → **gemessene Fernsicht = Distanz des fernsten noch
   sichtbaren Punkts**.

Keine Horizont-/Offset-/Verdeckungs-Probleme mehr — der Mensch löst die schwere
Wahrnehmungsaufgabe einmalig, der Worker macht nur noch Kontrastmessung.

## Meilensteine

| | Stand | Inhalt |
|---|---|---|
| ~~W1 Geometrie~~ | verworfen | `generate_landmarks.py` bleibt nur als Geometrie-Referenz |
| ~~W2 Kalibrierung~~ | verworfen | Skyline-Kreuzkorrelation (ohne DEM zu fragil) |
| **W3** Messung | ✅ gebaut | `measure_visibility.py`: Refpoints → Kontrast → gemessene km → Ingest |
| **W4** Backend/UI | ✅ gebaut | Weitsicht: `fernsicht_observed`, `webcam-ingest.php`, Admin-Anzeige |

## W3 — `measure_visibility.py`

Liest die Referenzpunkte token-gesichert über `api/refpoints.php` (self-contained:
pro Cam Bild-URL + Geometrie + Pixel), misst je Punkt den Kontrast, postet das
Ergebnis an `api/webcam-ingest.php` und pingt `api/external-heartbeat.php`.

**Zwei Kontrast-Metriken je Punkt-Typ** (weil ein Ort im Tal keinen Himmel als
Hintergrund hat wie ein Gipfel):

| Typ (`kind`) | Metrik | Schwelle | Idee |
|---|---|---|---|
| Gipfel (`peak`) | Weber-Kontrast Objekt-gegen-Himmel | `PEAK_CONTRAST_THRESHOLD` ≈ 0.02 | Koschmieder-Sichtweite; Gipfel verschmilzt im Dunst mit dem Himmel. Material-robust. |
| Ort (`c/t/v`), `manual` | lokaler Detailkontrast (std/mittel) | `PLACE_CONTRAST_THRESHOLD` ≈ 0.03 | „erkenne ich noch Struktur?"; Dunst glättet den Ort zum grauen Fleck. |

Nacht (mittlere Bild-Luminanz `< NIGHT_LUMA`) → keine Messung (`quality=night`).

**Zweites, unabhängiges Signal — Himmel-Klarheit (`sky_clarity` 0–100):** aus
echten Himmels-Pixeln des oberen Bildbands (über 360° gemittelt). Sattes Blau
(Rayleigh, klare Luft) → hoch; grau/weiss (Mie-Luftlicht durch Dunst/Nebel) → tief.
Braucht **keine Referenzpunkte** → für alle Cams verfügbar. Misst den Dunst-Zustand,
nicht km, und verwechselt hohe Bewölkung mit Dunst — das löst erst die Kombination
mit der Landmarken-Sicht auf (Landmarken scharf + Himmel grau = Wolken, nicht Dunst).

**Objekt-Maskierung:** Wald/Berg/Gebäude vor dem Himmel werden ausgeschlossen — ein
Pixel zählt nur als Himmel, wenn es hell + glatt (geringe Textur) + nicht-grün/
nicht-erdfarben ist, und nur der von oben **zusammenhängende** Himmel je Spalte (bis
zur Skyline). `sky_metrics.frac` = erkannter Himmel-Anteil (Reliabilität); Rohwerte
`sat`/`blue`/`bright` zum Kalibrieren.

**Robustheit gegen variablen Ziel-Kontrast** (Schnee, Berg-statt-Himmel-Hintergrund):
- **Monotonie:** Sichtweite ist monoton — wer X km weit sieht, sieht alles Nähere.
  Ein näherer Punkt mit künstlich niedrigem Kontrast gilt als sichtbar, wenn ein
  weiter entfernter sichtbar ist (hebt `measured_km` nicht an; `detail[].mono`).
  **Veto:** unterhalb `MONO_FLOOR` (Default 0.012) greift das nicht — dort ist real
  nichts zu sehen (Wolke davor, Verdeckung), das ist kein Dunst-Effekt.
- **Flacher Messpatch** bei Gipfeln: vertikal nur `radius/2` dicht an der Silhouetten-
  Kante (Kantenzeile übersprungen), damit ein Gipfel, der knapp über näheres Gelände
  ragt, nicht den Vordergrund mitmisst.
- **Selbstkalibrierende Baseline** (Migration 009): pro Punkt wird die Klarluft-
  Referenz (rollierendes Kontrast-Hoch) gelernt; sichtbar = Kontrast ≥
  `VISIBLE_FRACTION` (Default 0.4) der Baseline, sobald `BASELINE_MIN_SAMPLES`
  (Default 3) Messungen vorliegen — davor absolute Schwelle. `api/refpoints.php`
  liefert die Baseline, `webcam-ingest.php` zieht sie nach. `detail[].vis_mode` =
  `rel`/`abs`, `detail[].baseline` zeigt den Referenzwert.

**⚠ Kalibrierung nötig:** beide Schwellen an echten annotierten Bildern justieren.
`detail[]` enthält je Punkt `method`, `contrast` und `threshold`. Dazu:

```bash
# lokal, mit gesetzten Env-Vars — misst + druckt je Punkt den Rohkontrast, ohne zu posten
python measure_visibility.py --dry-run --cam <cam_id>
```

Der Rohkontrast steht zusätzlich in jeder Beobachtung unter `detail[]`, also auch
im Admin nach echten Läufen auswertbar.

### Env / Secrets (GitHub Actions Repository-Secrets)

| Secret | Beispiel |
|---|---|
| `REFPOINTS_URL` | `https://tool.wetteralarm.ch/weitsicht/stage/api/refpoints.php` |
| `INGEST_URL` | `https://tool.wetteralarm.ch/weitsicht/stage/api/webcam-ingest.php` |
| `HEARTBEAT_URL` | `https://tool.wetteralarm.ch/weitsicht/stage/api/external-heartbeat.php` |
| `WEBCAM_INGEST_TOKEN` | langer Zufallswert, **identisch** zu `WEBCAM_INGEST_TOKEN` in der Weitsicht-.env |

Optionale Tuning-**Variables** (nicht Secrets): `PEAK_CONTRAST_THRESHOLD`,
`PLACE_CONTRAST_THRESHOLD`, `PATCH_RADIUS_PX`, `NIGHT_LUMA`.

### Auslösung

`workflow_dispatch` (zuverlässiger Trigger kommt aus dem Weitsicht-Cron
`trigger_webcam_fetcher.php` via GitHub-API) + schedule-Fallback tagsüber stündlich.

## Beziehung zu Weitsicht

Ergebnis (gemessene Fernsicht je Cam) geht über `api/webcam-ingest.php` in die
Tabelle `fernsicht_observed` und wird im Admin neben dem Modell-Score angezeigt.
Details: `Weitsicht/Doku/` (SPEC §10, ENTSCHEIDUNGEN).

## Lizenz / Daten

Peaks/Orte: OpenStreetMap (ODbL). Livecam-Bilder: Wetter-Alarm/Roundshot. Code: intern.

## Keepalive

GitHub deaktiviert zeitgesteuerte Workflows in öffentlichen Repos nach 60 Tagen ohne Commit (`disabled_inactivity`); beim Hagel-Worker fehlten deshalb vom 31.08. bis 30.09.2026 alle Daten. [`.github/workflows/keepalive.yml`](.github/workflows/keepalive.yml) aktiviert am 1. und 15. jedes Monats alle Workflows des Repos über die API neu (`permissions: actions: write`, keine Fremd-Actions). Von Hand deaktivierte Workflows bleiben aus. Sofort auslösen: Actions → keepalive → Run workflow.

## Abhängigkeiten & Workflow-Härtung

Alle Workflows installieren mit `pip install -r requirements.txt` exakt die dort gepinnten Versionen (Stand 16.12.2026: `numpy` 2.5.5, `requests` 2.34.2, `Pillow` 13.0.0, ohne bekannte Lücken laut OSV). Pillow liest fremde Webcam-Bilder — Updates daher zeitnah einspielen (Versionen in `requirements.txt` erhöhen, dann Workflow manuell starten). Fremd-Actions sind auf Commit-SHA gepinnt (Kommentar nennt die Version: `actions/checkout` v4.4.0, `actions/setup-python` v5.6.0, `actions/upload-artifact` v4.6.2), Runner fix `ubuntu-24.04`, Rechte `contents: read`.
