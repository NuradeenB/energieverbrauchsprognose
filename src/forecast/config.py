"""Zentrale Konstanten und Pfade."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("FORECAST_DATA_DIR", ROOT / "data"))
SQL_DIR = ROOT / "sql"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

HORIZON_DAYS = 14
FORECAST_START = "2025-11-01"
REQUIRED_GROUPS = ("G01", "G05")

# Evaluation: Rolling-Origin-Fenster im 14-Tage-Abstand ab diesem Prognosestart.
# Die letzten HOLDOUT_WINDOWS Fenster werden nur für die finale Bewertung genutzt,
# nie für die Modellauswahl.
FIRST_ORIGIN = "2024-10-31"
HOLDOUT_WINDOWS = 7
BAND_QUANTILES = (0.1, 0.9)  # empirisches 80-%-Band

# Annahme für die Wetter-Sensitivität: Standardabweichung des Temperatur-
# Prognosefehlers in °C an Tag 1 bzw. Tag 14, linear dazwischen.
WEATHER_ERROR_C = (1.0, 3.5)
SENSITIVITY_RUNS = 5      # simulierte Wetterprognosen je Holdout-Fenster
UNCERTAINTY_RUNS = 200    # Monte-Carlo-Läufe für Band und simulierte Unsicherheit

# Heizgrenztemperatur für Heizgradtage (VDI 3807 / DIN 4108: 15 °C)
HEATING_BASE_C = 15.0

# Ausreißer: Rest nach Temperaturbereinigung weicht um mehr als so viele MAD ab.
# Bei 5 liegen alle markierten Werte ≥ 50 % neben dem Temperaturmodell, alle übrigen ≤ 12 %.
OUTLIER_THRESHOLD_MAD = 5.0

# Auffälliger Tag: Abweichung vom mittleren Prognoseniveau der Gruppe
NOTABLE_DEVIATION = 0.10

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:14b")
OLLAMA_TIMEOUT_S = 180
