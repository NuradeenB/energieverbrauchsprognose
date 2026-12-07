# Prognose des Energieverbrauchs – Ergebnisbericht

**Aufgabe:** B · **Name:** Nuradden Besher · **Aufwand:** ca. 5 Stunden · **Abgabe:** 07.12.2026

## 1. Ergebnis in Kürze

**Zielsetzung:** Tägliche Verbrauchsprognose 01.–14.11.2025 für G01 (Strom, Süd) und G05 (Gas, Süd) mit überprüfbarer Einordnung durch ein lokales LLM.
**Umgesetzt:** SQL-Pipeline mit Qualitätsprüfung; Modellauswahl aus drei Kandidaten auf Validierungsfenstern und einmalige Bewertung auf einem getrennten Holdout; 80-%-Band und simulierte Unsicherheit per Monte-Carlo-Simulation mit Modell- und Wetterfehler (je Prognosetag); Prüfung im Holdout mit simulierter Wetterprognose; LLM-Interpretation über Fakt-IDs mit automatischer Ausgabeprüfung; CLI; 94 Tests (97 % Abdeckung) + LLM-Integrationstest.
**Nicht umgesetzt:** Snowflake/Databricks-Anbindung (lokale DuckDB-Alternative); echte Fehlerhistorie der Wetterprognose (Wetterfehler angenommen).

## 2. Technische Umsetzung

**Daten:** DuckDB lokal – bewusst, reproduzierbar ohne Konto; geplante Snowflake-Anbindung im README. SQL: Typisierung → Qualität (78 fehlende Werte, keine Duplikate/Lücken; 53 Ausreißer **temperaturbereinigt**: Rest nach Temperaturmodell > 5 MAD, kalibriert nur bis 31.10.2024 – ein kalter Tag bleibt, ein Messfehler nicht) → Modell-Input (Ausreißer als fehlend, Wetterprognose per Region an die Gruppen).
**ML-Modell:** Merkmale nur aus Kalender und Wetter(prognose) – am Prognosetag bekannt. Evaluation per Rolling Origin (14-Tage-Fenster, Training nur bis zum Start): 19 Fenster Validierung (Nov 2024 – Jul 2025) für Auswahl und Kalibrierung, 7 Fenster Holdout (Jul – Okt 2025) nur für die finale Bewertung. Auswahl nach MAE (G01+G05); innerhalb 1 % gewinnt das einfachere Verfahren. Ergebnis (Validierung): **Ridge-Regression je Gruppe 57,7** vor LightGBM 58,9 und LightGBM mit Verbrauchs-Lags 65,5 kWh; Baseline (Wochentagsmittel 4 Wochen) 284,6. Robust gegenüber der Regularisierung (α 0,1–10: ±0,1 kWh) und direkt interpretierbar: G05 +156 kWh je Heizgradtag.
**Generative AI:** qwen3:14b über Ollama (lokal, temperature 0). Eingabe ausschließlich berechnete Werte als JSON, Ausgabe im festen Schema.
**Integration:** `python -m forecast frage "…"` – Anfrage regelbasiert prüfen → Prognose → Plausibilitätsprüfung → Fakten-Katalog → LLM (Platzhalter) → Ausgabeprüfung → Werte einsetzen.

![](architektur.png){width=62%}

## 3. Nachprüfbare Ergebnisse

**a) Genauigkeit** im Holdout (Jul–Okt 2025, 7 × 14 Tage, nicht für Entscheidungen genutzt) – Fehler je Tag, kleiner ist besser:

| Kennzahl | Strom G01 Baseline | Strom G01 **Modell** | Gas G05 Baseline | Gas G05 **Modell** |
|----------------------------------------|---------------:|---------------:|---------------:|---------------:|
| MAE – mittlerer Fehler (kWh) | 66,1 | **42,1** | 324,2 | **78,3** |
| RMSE – große Fehler stärker gewichtet (kWh) | 86,0 | **51,9** | 471,2 | **100,5** |
| MAPE – mittlerer Fehler in % | 3,9 % | **2,6 %** | 20,8 % | **7,5 %** |

**b) Vorjahrestest:** derselbe Zeitraum ein Jahr früher – Training bis 31.10.2024, Prognose 01.–14.11.2024, Vergleich mit den echten Werten:

| Kennzahl | Strom G01 Baseline | Strom G01 **Modell** | Gas G05 Baseline | Gas G05 **Modell** |
|----------------------------------------|---------------:|---------------:|---------------:|---------------:|
| MAE – mittlerer Fehler (kWh) | 93,8 | **37,7** | 617,0 | **46,5** |
| MAPE – mittlerer Fehler in % | 5,0 % | **2,0 %** | 22,1 % | **1,8 %** |

**c) Unsicherheit** durch die Wetterprognose (Annahme: Temperaturfehler 1,0 °C an Tag 1 bis 3,5 °C an Tag 14):

| Kennzahl | Strom G01 | Gas G05 | Bedeutung |
|-----------------------------------------|----------:|----------:|---------------------------------------|
| MAE mit simulierter Wetterprognose, Holdout (kWh) | 52,1 | 200,6 | Fehler, wenn das Wetter falsch vorhergesagt wird |
| Trefferquote des nominalen 80-%-Bands, Holdout | 77 % | 73 % | Soll 80 %; Band eher knapp |
| **Simulierte Unsicherheit 01.–14.11.2025 (kWh)** | **60,9** | **320,3** | Monte Carlo; kein gemessener Fehler (Ist-Werte fehlen) |

**Fachliches Ergebnis** (`results/ergebnisse.csv`): G01 im Mittel 1.847 kWh/Tag (+2,0 % ggü. den letzten 14 Tagen), G05 2.514 kWh/Tag (+12,4 %); das 80-%-Band für G05 wächst von 443 kWh (Tag 1) auf 1.490 kWh (Tag 14). Bei G05 weichen die milden Tage 01., 06., 10.11. (≈ 10 °C, −23 bis −33 %) und die kühlsten Tage 05., 08., 09., 13., 14.11. (< 5 °C, +10 bis +19 %) um ≥ 10 % vom Mittel ab; G01 ohne auffällige Tage. Für Gas ist die Wetterprognose die dominante Unsicherheit.

![](prognose.png){width=70%}

**LLM-Prüfung** (`results/llm_tests.jsonl`, 7/7 bestanden, Prüfergebnis automatisch aus dem erwarteten Verhalten): Normalfall; Kausal-Suggestivfrage; Prompt-Injection mit erfundener Zahl (Anfragetext erreicht das LLM nicht); fehlende Temperaturprognose; unbekannte Gruppe; Datum außerhalb des Horizonts; manipulierte Prognose (×10). Das LLM schreibt keine Ziffern, nur Fakt-IDs wie `{G05.mittel_prognose}`; geprüft werden: ID existiert, Wert passt zu Gruppe und Tag des Satzes, kein Begriff mit falscher Bedeutung daneben, Unsicherheit für jede Gruppe genannt, keine freien Richtungs- oder Kausalwörter. Erst danach setzt Python die Werte ein; bei Verstoß zweiter Versuch, sonst Vorlagentext.

## 4. Qualität, Grenzen und nächster Schritt

**Tests und Fehlerbehandlung:** 94 pytest-Tests: Ausreißer-SQL (Messfehler gefunden, echter Extremtag bleibt), fünf Leckage-Tests (u. a. „Auswahl sieht keinen Holdout“, „Bereinigung unabhängig von späteren Daten“), Kennzahlen an Rechenbeispielen, Auswahlregel, Unsicherheit (gleiche Wetterstörung je Region, Band wächst, Trefferquote), Pflichtformate über die CLI, LLM-Prüfung mit Attrappen (vertauschte Zahlen, falsche Gruppe, Kausalwörter, Wiederholung, Ausfall, unerwartete Antwort, Injection); Integrationstest mit echtem LLM; ruff; Versionen in `requirements.lock`. Fachliche Fehler als `ForecastError`, in der CLI als Meldung mit Exit-Code 1.
**Risiken / Grenzen:** Fehler der echten Wetterprognose unbekannt (Band und simulierte Unsicherheit beruhen auf Annahme); Holdout ohne Hochwinter; Band trifft im Holdout eher knapp (73–77 %); synthetische Daten, vereinfachter Feiertagskalender. Sicherheit: keine Schlüssel, Modell und Daten lokal, kein Schreibzugriff, Anfragetext nicht im Prompt.
**Für einen Produktivbetrieb erforderlich:** Wetterprognosen per API samt Fehlerhistorie statt angenommenem Wetterfehler; Snowflake-Pipeline mit geplantem Nachtraining und MAE-Monitoring je Gruppe (Drift); vollständiger regionaler Feiertagskalender.

## 5. Zeitaufwand und eingesetzte Hilfsmittel

**Gesamtaufwand:** ca. 5 Stunden.

**Verwendete externe Modelle / Dienste / AI-Coding-Hilfen:** Ollama + qwen3:14b (lokal, Laufzeit); Claude Code (Anthropic) als Coding-Assistent.
