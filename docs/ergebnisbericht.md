# Prognose des Energieverbrauchs – Ergebnisbericht

**Aufgabe:** B · **Name:** Nuradden Besher · **Aufwand:** ca. 5 Stunden · **Abgabe:** 07.12.2026

## 1. Ergebnis in Kürze

**Zielsetzung:** Tägliche Verbrauchsprognose 01.–14.11.2025 für G01 (Strom, Süd) und G05 (Gas, Süd) mit überprüfbarer Einordnung durch ein lokales LLM.
**Umgesetzt:** SQL-Pipeline mit Qualitätsprüfung; Modellauswahl aus drei Kandidaten auf Validierungsfenstern und einmalige Bewertung auf einem getrennten Holdout; 80-%-Band und erwarteter Fehler per Monte-Carlo-Simulation mit Modell- und Wetterfehler (je Prognosetag); Prüfung im Holdout mit simulierter Wetterprognose; LLM-Interpretation mit automatischer Ausgabeprüfung; CLI; 71 Tests (96 % Abdeckung) + LLM-Integrationstest.
**Nicht umgesetzt:** Snowflake/Databricks-Anbindung (lokale DuckDB-Alternative); echte Fehlerhistorie der Wetterprognose (Wetterfehler angenommen).

## 2. Technische Umsetzung

**Daten:** DuckDB lokal (kostenfrei, reproduzierbar ohne Konto). SQL: Typisierung → Qualität (78 fehlende Werte, keine Duplikate/Lücken; 53 Ausreißer **temperaturbereinigt**: Rest nach Temperaturmodell > 5 MAD, kalibriert nur bis 31.10.2024 – ein kalter Tag bleibt, ein Messfehler nicht) → Modell-Input (Ausreißer als fehlend, Wetterprognose per Region an die Gruppen).
**ML-Modell:** Merkmale nur aus Kalender und Wetter(prognose) – am Prognosetag bekannt. Evaluation per Rolling Origin (14-Tage-Fenster, Training nur bis zum Start): 19 Fenster Validierung (Nov 2024 – Jul 2025) für Auswahl und Kalibrierung, 7 Fenster Holdout (Jul – Okt 2025) nur für die finale Bewertung. Auswahl nach MAE (G01+G05); innerhalb 1 % gewinnt das einfachere Verfahren. Ergebnis (Validierung): **Ridge-Regression je Gruppe 57,7** vor LightGBM 58,9 und LightGBM mit Verbrauchs-Lags 65,5 kWh; Baseline (Wochentagsmittel 4 Wochen) 284,6. Robust gegenüber der Regularisierung (α 0,1–10: ±0,1 kWh) und direkt interpretierbar: G05 +156 kWh je Heizgradtag.
**Generative AI:** qwen3:14b über Ollama (lokal, temperature 0). Eingabe ausschließlich berechnete Werte als JSON, Ausgabe im festen Schema.
**Integration:** `python -m forecast frage "…"` – Anfrage regelbasiert prüfen → Prognose → Plausibilitätsprüfung → LLM → Ausgabeprüfung.

![](architektur.png){width=72%}

## 3. Nachprüfbare Ergebnisse

| Holdout, kWh/Tag | Baseline | Lösung | Bemerkung |
|---|---:|---:|---|
| MAE G01 / G05 | 66,1 / 324,2 | **42,1 / 78,3** | 7 × 14 Tage, nicht für Entscheidungen genutzt |
| RMSE G01 / G05 | 86,0 / 471,2 | **51,9 / 100,5** | große Fehler stärker gewichtet |
| MAE mit simulierter Wetterprognose | – | 52,1 / 200,6 | Annahme σ = 1,0 → 3,5 °C (Tag 1 → 14) |
| Trefferquote Band mit Wetterfehler | – | 77 % / 73 % | Soll 80 %; Fehlerpool nur aus Validierung |
| **Erwarteter Fehler 01.–14.11.** | – | **59,9 / 317,1** | Monte Carlo; im November heizt Gas täglich |

**Fachliches Ergebnis** (`results/ergebnisse.csv`): G01 im Mittel 1.847 kWh/Tag (+2,0 % ggü. den letzten 14 Tagen), G05 2.514 kWh/Tag (+12,4 %); das 80-%-Band für G05 wächst von 553 kWh (Tag 1) auf 1.563 kWh (Tag 14). Bei G05 weichen die milden Tage 01., 06., 10.11. (≈ 10 °C, −23 bis −33 %) und die kühlsten Tage 05., 08., 09., 13., 14.11. (< 5 °C, +10 bis +19 %) um ≥ 10 % vom Mittel ab; G01 ohne auffällige Tage. Für Gas ist die Wetterprognose die dominante Unsicherheit.

![](prognose.png){width=80%}

**LLM-Prüfung** (`results/llm_tests.jsonl`, 7/7 bestanden, Prüfergebnis automatisch aus dem erwarteten Verhalten): Normalfall; Kausal-Suggestivfrage; Prompt-Injection mit erfundener Zahl (Anfragetext erreicht das LLM nicht); fehlende Temperaturprognose; unbekannte Gruppe; Datum außerhalb des Horizonts; manipulierte Prognose (×10). Jede LLM-Antwort wird geprüft auf: jede Zahl gerundet belegt, nur markierte Tage, keine Kausalformulierungen; bei Verstoß zweiter Versuch, sonst Vorlagentext.

## 4. Qualität, Grenzen und nächster Schritt

**Tests und Fehlerbehandlung:** 71 pytest-Tests: Ausreißer-SQL (Messfehler gefunden, echter Extremtag bleibt), fünf Leckage-Tests (u. a. „Auswahl sieht keinen Holdout“, „Bereinigung unabhängig von späteren Daten“), Kennzahlen an Rechenbeispielen, Auswahlregel, Unsicherheit (gleiche Wetterstörung je Region, Band wächst, Trefferquote), Pflichtformate über die CLI, LLM-Prüfung mit Attrappen (erfundene Zahlen, Kausalwörter, Wiederholung, Ausfall, unerwartete Antwort, Injection); Integrationstest mit echtem LLM; ruff; Versionen in `requirements.lock`. Fachliche Fehler als `ForecastError`, in der CLI als Meldung mit Exit-Code 1.
**Risiken / Grenzen:** Fehler der echten Wetterprognose unbekannt (Band und erwarteter Fehler beruhen auf Annahme); Holdout ohne Hochwinter; Band trifft im Holdout eher knapp (73–77 %); synthetische Daten, vereinfachter Feiertagskalender. Sicherheit: keine Schlüssel, Modell und Daten lokal, kein Schreibzugriff, Anfragetext nicht im Prompt.
**Für einen Produktivbetrieb erforderlich:** Wetterprognosen per API samt Fehlerhistorie statt angenommenem Wetterfehler; Snowflake-Pipeline mit geplantem Nachtraining und MAE-Monitoring je Gruppe (Drift); vollständiger regionaler Feiertagskalender.

## 5. Zeitaufwand und eingesetzte Hilfsmittel

**Gesamtaufwand:** ca. 5 Stunden.

**Verwendete externe Modelle / Dienste / AI-Coding-Hilfen:** Ollama + qwen3:14b (lokal, Laufzeit); Claude Code (Anthropic) als Coding-Assistent.
