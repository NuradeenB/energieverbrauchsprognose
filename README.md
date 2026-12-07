# Prognose des Energieverbrauchs

14-Tage-Verbrauchsprognose (01.–14.11.2025) für G01 (Strom) und G05 (Gas): SQL-Datenaufbereitung,
Modellauswahl mit getrenntem Holdout, Unsicherheitsband mit Modell- und Wetterfehler und überprüfbare LLM-Interpretation.

**Aufgabe:** B – Prognose des Energieverbrauchs · **Autor:** Nuradden Besher

![Systemarchitektur](docs/architektur.png)

Ablauf einer Anfrage als UML-Aktivitätsdiagramm: [`docs/ablauf.png`](docs/ablauf.png)

Beide Diagramme sind als Code gepflegt (`docs/diagramme/architektur.d2` mit [D2](https://d2lang.com),
`docs/diagramme/ablauf.puml` mit [PlantUML](https://plantuml.com)) und werden mit `docs/diagramme/build.sh`
als PNG und SVG erzeugt (`brew install d2 plantuml`).

## Startanleitung

1. **Voraussetzungen:** Python ≥ 3.11; für die LLM-Interpretation [Ollama](https://ollama.com) mit
   `ollama pull qwen3:14b` (alle anderen Schritte laufen ohne).
2. **Installation:**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.lock && pip install -e . --no-deps   # exakt getestete Versionen
   # alternativ ohne Versionssperre: pip install -e ".[dev]"
   ```
3. **Datenimport:** automatisch – DuckDB liest `data/*.csv` und führt `sql/01–03` aus.
4. **Ausführen:**
   ```bash
   python -m forecast qualitaet       # Datenqualitätsbericht (SQL)
   python -m forecast modellauswahl   # Kandidatenvergleich auf der Validierung + Robustheit
   python -m forecast evaluieren      # Holdout, Band-Trefferquoten, Holdout mit simulierter Wetterprognose
   python -m forecast prognose        # → results/ergebnisse.csv, metrics.json, evaluation_details.json
   python -m forecast llm-tests       # → results/llm_tests.jsonl (benötigt Ollama)
   python -m forecast alles           # alle Schritte
   ```
5. **Demo-Anfrage:**
   ```bash
   python -m forecast frage "Erstelle die Verbrauchsprognose für G01 und G05 für die nächsten 14 Tage. Welche Tage weichen auffällig vom üblichen Verbrauch ab?"
   ```
6. **Qualitätssicherung:**
   ```bash
   pytest                      # 94 Tests, ca. 25 s, ohne LLM
   pytest -m integration       # Integrationstest mit echtem LLM (Ollama)
   pytest --cov=forecast       # Testabdeckung (97 %)
   ruff check src tests        # Linting
   ```

## Methodik

### Daten (DuckDB, lokal)

Die SQL-Verarbeitung läuft **bewusst lokal mit DuckDB**: Das Projekt soll ohne Konto, Zugangsdaten und
Netzwerkzugriff in wenigen Minuten reproduzierbar sein. Ein Snowflake- oder Databricks-Zugang wurde nicht
eingerichtet; die SQL-Logik ist so geschrieben, dass sie mit kleinen Anpassungen nach Snowflake übertragbar ist
(siehe „Geplante Anbindung an Snowflake“).

| Schritt | Inhalt |
|---|---|
| `sql/01_staging.sql` | Typisierung der Rohdaten |
| `sql/02_qualitaet.sql` | Ausreißer **temperaturbereinigt**: je Gruppe Temperaturmodell (Verbrauch ≈ a + b · Heizgradtage), Rest > 5 MAD → Ausreißer: 53; fehlende Werte: 78; Duplikate und Kalenderlücken: 0 |
| `sql/03_modell_input.sql` | Ausreißer → NULL (nicht geschätzt); Wetterprognose per Region an die Gruppen |

Die Ausreißerregel wird nur mit Daten bis 31.10.2024 (vor dem ersten Testfenster) kalibriert und nutzt kein
Zeitfenster in die Zukunft – kein Testzeitraum beeinflusst die Bereinigung (per Test abgesichert). Alle markierten
Werte liegen ≥ 50 % neben dem Temperaturmodell, alle übrigen ≤ 12 %; extreme, aber zur Temperatur passende Tage
(z. B. G01 am 23.01.2025 bei −8 °C) bleiben erhalten.

### Merkmale und Datenleckage

Temperatur, Heizgradtage (Basis 15 °C), Wochentag, Feiertag, Jahreszeit (sin/cos), Gruppe – alle am Prognosetag
bekannt (Kalender, Wetterprognose). Verzögerte Verbrauchswerte (≥ 14 Tage) waren Kandidat und wurden verworfen.
Fünf Tests sichern zeitliche Korrektheit ab (`tests/test_leakage.py`, `tests/test_data.py`).

### Evaluationsprotokoll

Rolling Origin mit 14-Tage-Fenstern; jedes Verfahren wird je Fenster nur mit Daten bis zum Prognosestart trainiert.

| Teil | Fenster | Testzeitraum | Zweck |
|---|---:|---|---|
| Validierung | 19 | 01.11.2024 – 24.07.2025 | Modellauswahl, Robustheit, Kalibrierung des Bands |
| Holdout | 7 | 25.07.2025 – 30.10.2025 | einmalige finale Bewertung (`metrics.json`) |

Ein Test stellt sicher, dass Modellauswahl und Robustheitsprüfung keine Holdout-Fenster sehen.

### Modellauswahl (Validierung, MAE kWh/Tag)

Kriterium: MAE über G01 + G05. Liegen Kandidaten innerhalb von 1 %, gewinnt das einfachere Verfahren.

| Kandidat | G01 | G05 | Gesamt |
|---|---:|---:|---:|
| Baseline: Wochentagsmittel der letzten 4 Wochen | 88,3 | 480,2 | 284,6 |
| **Ridge-Regression je Gruppe (gewählt)** | **41,2** | **74,1** | **57,7** |
| LightGBM global | 40,6 | 77,1 | 58,9 |
| LightGBM + Verbrauchs-Lags | 46,6 | 84,4 | 65,5 |

Das lineare Modell ist genauer und einfacher; es ist zudem direkt interpretierbar
(G05: +156 kWh je Heizgradtag; G01: Wochenende rund −70 bis −80 kWh). Robustheit: Regularisierung
α = 0,1 … 10 ändert den MAE um höchstens 0,1 kWh. Nachträglich geprüft: Ein Mittel aus Ridge und LightGBM wäre
rund 1 kWh/Tag genauer; zugunsten der Erklärbarkeit nicht übernommen (Wetterunsicherheit > 100 kWh/Tag).

### LLM: Grounding und Validierung

- Die Anfrage wird **regelbasiert** ausgewertet (Gruppen-IDs, Datumsangaben); der Anfragetext erreicht das LLM nie.
- **Fakten-IDs statt Zahlen** (`src/forecast/facts.py`): Python legt für jeden berechneten Wert einen Fakt mit
  eindeutiger ID und fertig formatiertem Wert an, z. B. `G05.mittel_prognose` → „2.514 kWh“ oder
  `G05.veraenderung_14_tage` → „12,4 % höher als in den letzten 14 Tagen“ (insgesamt 192 Fakten: allgemein, je Gruppe,
  je Tag). Das LLM (qwen3:14b über Ollama, lokal, `temperature=0`) erhält nur diesen Katalog und schreibt **keine
  Ziffern**, sondern Platzhalter wie `{G05.mittel_prognose}`. Das LLM formuliert, Python liefert die Zahlen.
- Jede Antwort wird geprüft (`src/forecast/llm.py`): festes JSON-Schema mit Längengrenzen; jede ID existiert; keine
  Ziffern außerhalb von Platzhaltern; jeder Satz mit Gruppenwerten nennt genau diese Gruppe (ein Satz über Gas darf
  keinen Strom-Wert enthalten); Tageswerte eines Satzes gehören zum selben Tag; ein Fakt steht nicht neben einem
  Begriff, der ihm eine falsche Bedeutung gibt (z. B. „auffällige Tage“ neben „außerhalb des Bands“); die
  Zusammenfassung behandelt jede Gruppe, das Feld `unsicherheit` nennt sie für jede Gruppe; Richtungswörter
  („steigt“, „höher“) nur über Fakten; keine kausalen Formulierungen („verursacht“, „weil“, „zurückzuführen“ …).
- Fakten beschreiben sich selbst: `G05.anzahl_auffaellige_tage` → „8 auffällige Tage (Abweichung von mindestens
  10 % vom Gruppenmittel der Prognose)“, `band_niveau` → „nominal 80 %“.
- Erst nach bestandener Prüfung setzt Python die Werte ein; die genutzten IDs stehen als `datenreferenzen` in der
  Antwort. Die Liste der auffälligen Tage erzeugt Python selbst. Bei Verstoß zweiter Versuch mit Prüfmeldungen,
  danach Vorlagentext aus denselben Fakten.
- Vor dem LLM: Plausibilitätsprüfung (Wetterdaten für jede angefragte Gruppe vollständig – auch wenn eine Gruppe
  ganz fehlt –, Prognose im 0,5–1,5-fachen historischen Bereich).
- **Definition „auffälliger Tag“:** Tagesprognose weicht um mindestens 10 % vom Mittel der eigenen 14-Tage-Prognose
  ab. Das zeigt, welche Tage *innerhalb des Zeitraums* herausstechen (bei Gas die kalten und milden Tage). Alternative
  wäre ein Vergleich mit dem historisch üblichen Verbrauch derselben Jahreszeit; diese Information steckt bereits im
  Fakt `veraenderung_vorjahr`.

### Geplante Anbindung an Snowflake

| Baustein | Lokal (umgesetzt) | Snowflake (geplant) |
|---|---|---|
| Laden | `read_csv(...)` in `sql/01_staging.sql` | interne Stage, `PUT` der CSV-Dateien, `COPY INTO verbrauch_raw FROM @stage FILE_FORMAT = (TYPE = CSV, SKIP_HEADER = 1)` |
| Parameter | `SET VARIABLE` / `getvariable(...)` | Session-Variablen: `SET heizgrenze_c = 15;` und Zugriff über `$heizgrenze_c` |
| Qualität, Modell-Input | `sql/02`, `sql/03` als Tabellen und View | gleiche Logik als Views; `median`, `regr_slope`, `regr_intercept` gibt es in Snowflake; `count(*) FILTER (WHERE …)` wird `COUNT_IF(…)`, Datumsdifferenz `DATEDIFF('day', …)` |
| Python-Anbindung | `duckdb.connect()` in `src/forecast/data.py` | `snowflake-connector-python` bzw. Snowpark; nur `data.connect()` wird ausgetauscht, der Rest der Pipeline bleibt |
| Zugangsdaten | keine | Umgebungsvariablen `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_ROLE`, `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_DATABASE`; Authentifizierung per Key-Pair statt Passwort |
| Betrieb | manueller CLI-Aufruf | täglicher Snowflake Task: neue Daten laden, Prognose rechnen, Ergebnis in eine Tabelle `PROGNOSE` schreiben; Monitoring des MAE je Gruppe |

## Ergebnisse

**Holdout** (kWh pro Tag, nur Tage mit gültigem Ist-Wert):

| Gruppe | Baseline MAE | Modell MAE | Baseline RMSE | Modell RMSE | Modell MAPE |
|---|---:|---:|---:|---:|---:|
| G01 (Strom) | 66,1 | **42,1** | 86,0 | **51,9** | 2,6 % |
| G05 (Gas) | 324,2 | **78,3** | 471,2 | **100,5** | 7,5 % |
| Gesamt | 197,9 | **60,6** | 342,0 | **80,4** | 5,1 % |

**Vorjahrestest** – derselbe Zeitraum ein Jahr vor der Prognose (Training bis 31.10.2024, Prognose 01.–14.11.2024,
gemessenes Wetter; erstes Validierungsfenster):

| Gruppe | Baseline MAE | Modell MAE | Baseline MAPE | Modell MAPE | größter Tagesfehler |
|---|---:|---:|---:|---:|---:|
| G01 (Strom) | 93,8 | **37,7** | 5,0 % | **2,0 %** | 159 kWh |
| G05 (Gas) | 617,0 | **46,5** | 22,1 % | **1,8 %** | 151 kWh |

### Unsicherheit der Prognose (`src/forecast/uncertainty.py`)

Die Kennzahlen oben gelten für gemessene Temperaturen. Die Zukunftsprognose beruht aber auf einer Wetterprognose.
Band und simulierte Unsicherheit werden deshalb per **Monte-Carlo-Simulation** (200 Läufe) bestimmt: Je Lauf wird die
Temperatur gestört (Annahme σ = 1,0 °C an Tag 1 bis 3,5 °C an Tag 14; gleiche Störung für Gruppen einer Region),
das Modell rechnet damit, und ein gezogener Backtest-Fehler der Gruppe kommt hinzu. Das Band ist das
10./90. Perzentil, also ein **nominales** 80-%-Band – es wächst mit dem Prognosetag. Wie oft es tatsächlich trifft,
zeigt die Prüfung im Holdout unten (73–77 %).

Für die 14 Zukunftstage gibt es keine Ist-Werte und deshalb **keinen gemessenen Fehler**. Die folgende Tabelle zeigt
die **simulierte Unsicherheit**: die mittlere Abweichung, die aus Modellfehler und angenommenem Wetterfehler zu
erwarten ist.

| 01.–14.11.2025 | simulierte Unsicherheit (mittlere Abweichung) | Bandbreite Tag 1 | Bandbreite Tag 14 |
|---|---:|---:|---:|
| G01 (Strom) | 60,9 kWh/Tag | 146 kWh | 260 kWh |
| G05 (Gas) | 320,3 kWh/Tag | 443 kWh | 1.490 kWh |

**Prüfung im Holdout** mit simulierter, fehlerhafter Wetterprognose (5 je Fenster; Fehlerpool nur aus der
Validierung):

| | MAE gemessene Temperatur | MAE mit Wetterprognose | Trefferquote Band (Soll 80 %) |
|---|---:|---:|---:|
| G01 | 42,1 | 52,1 | 77 % |
| G05 | 78,3 | 200,6 | 73 % |

Im Holdout (Juli–Oktober) heizt Gas an vielen Tagen nicht – ein Temperaturfehler wirkt dort schwächer. Im
November wird täglich geheizt; deshalb ist die simulierte Unsicherheit für den Prognosezeitraum (320 kWh) deutlich höher
als im Holdout (201 kWh). **Für Gas ist die Wetterprognose die dominante Unsicherheitsquelle.**

Dateien: `results/ergebnisse.csv` (28 Zeilen), `results/metrics.json` (Holdout), `results/llm_tests.jsonl`
(7 Fälle), `results/evaluation_details.json` (Auswahl, Robustheit, Validierung, Vorjahrestest, Trefferquoten, Wetter, Unsicherheit),
`docs/prognose.png`.

## Qualitätssicherung

| Testdatei | Prüft |
|---|---|
| `test_data.py` | SQL-Qualitätsbericht; eingepflanzter Ausreißer wird gefunden, echter Extremtag bleibt; Bereinigung unabhängig von späteren Daten; fehlende Datei; Wetter-Join |
| `test_leakage.py` | Merkmale ohne Zielwert, Lags ≥ Horizont, Backtest ignoriert Zukunft, Holdout nie in der Auswahl |
| `test_models.py` | Kennzahlen, Baseline und Band an bekannten Rechenbeispielen; Ridge findet bekannten Heizeffekt |
| `test_evaluation.py` | Auswahlregel, Auswahl bestätigt Produktionsmodell, Modell schlägt Baseline, Band-Trefferquote mit und ohne Wetterfehler |
| `test_pipeline.py` | Prognoseformat; Ablehnung fehlender, verschobener oder doppelter Wetterdaten, auch einer ganz fehlenden Gruppe (Regressionstest); unvollständige andere Gruppe blockiert die Anfrage nicht und unplausibler Werte; Grafik |
| `test_uncertainty.py` | gleiche Wetterstörung je Region; Störung wächst von 1,0 auf 3,5 °C; Band enthält Prognose und wird breiter; simulierte Unsicherheit > Holdout-MAE; reproduzierbar |
| `test_llm.py` | Ablehnung ohne LLM-Aufruf (auch ungültiges Datum); Anfragetext nie im Prompt; Fakten deutsch formatiert und richtig zugeordnet; abgelehnt werden: unbekannte IDs, Ziffern außerhalb von Platzhaltern, Werte der falschen Gruppe, freie Richtungs- und Kausalwörter; Regressionstests „vertauschte Zahlen“ und „T01: auffällige Tage = außerhalb des Bands“; Tageswerte verschiedener Tage; Unsicherheit für jede Gruppe; keine Division durch null; Wiederholung; Rückfall bei Ausfall oder unerwarteter Antwort; Vorlage besteht eigene Prüfung |
| `test_outputs.py` | Pflichtformat von `ergebnisse.csv`, `metrics.json`, `llm_tests.jsonl` über die CLI; Fehlermeldung statt Traceback |
| `test_llm_integration.py` | echte Antwort von qwen3:14b besteht alle Prüfungen (`-m integration`) |

## Reproduzierbarkeit und Betrieb

- Exakt getestete Bibliotheksversionen in `requirements.lock`.
- Deterministisch: feste Seeds (Modelle, Wetter-Simulation), LLM mit `temperature=0, seed=0`.
- Konfiguration nur über Umgebungsvariablen, keine Schlüssel: `OLLAMA_URL` (Standard `http://localhost:11434`),
  `OLLAMA_MODEL` (Standard `qwen3:14b`), `FORECAST_DATA_DIR` (Standard `data/`).
- Sicherheit: Daten und Modell bleiben lokal; kein Schreibzugriff auf externe Systeme; Anfragetext wird nicht an
  das LLM weitergegeben (Schutz vor Prompt-Injection); LLM-Ausfall oder unerwartete Antwort führt zu Vorlagentext,
  nicht zu Abbruch; erwartbare Fehler (fehlende Dateien, ungültige Eingaben) als Meldung mit Exit-Code 1.

## Grenzen

- Der Fehler der echten Wetterprognose ist unbekannt; mit einer Fehlerhistorie des Wetterdienstes würde die Annahme
  (σ 1,0 → 3,5 °C) ersetzt.
- Holdout umfasst Spätsommer/Herbst (Juli–Oktober), keinen Hochwinter.
- Synthetische Daten, vereinfachter Feiertagskalender; Ausreißer ausgeschlossen, nicht fachlich geklärt.
- Band und simulierte Unsicherheit beruhen auf einem angenommenen Wetterprognosefehler; im Holdout trifft das Band
  73–77 % statt 80 % (eher knapp).
- Die LLM-Prüfung sichert Werte, Gruppenzuordnung und Formulierungen ab; ob ein Satz inhaltlich sinnvoll gewichtet,
  prüft sie nicht. Die Gruppenzuordnung arbeitet satzweise (ein Satz ohne Gruppennamen gilt der zuletzt genannten).

## Zeitaufwand und Hilfsmittel

| Block | Zeit (ca.) |
|---|---:|
| Daten und SQL | 1,5 h |
| ML-Modell und Evaluation | 2,5 h |
| Generative AI und Integration | 2,0 h |
| Tests, Dokumentation | 2,0 h |
| **Gesamt** | **8,0 h** |

Eingesetzte Hilfsmittel: Ollama mit qwen3:14b (lokal, Laufzeitkomponente); Claude Code (Anthropic) als
Coding-Assistent bei Umsetzung und Dokumentation.
