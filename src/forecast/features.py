"""Merkmale, die zum Prognosezeitpunkt bekannt sind: Wetter(prognose) und Kalender.

Das Produktionsmodell nutzt bewusst keine verzögerten Verbrauchswerte (Lags):
In der Modellauswahl verschlechterten sie die Prognose (siehe evaluation.py).
Die Lag-Merkmale existieren nur als Vergleichskandidat.
"""

import numpy as np
import pandas as pd

from forecast.config import HEATING_BASE_C, HORIZON_DAYS

FEATURES = [
    "temperatur_c",
    "heizgradtage",
    "wochentag",
    "wochenende",
    "feiertag",
    "jahr_sin",
    "jahr_cos",
    "ist_gas",
    "gruppe_id",
]

# Verzögerungen ≥ Horizont: Für jeden Tag im 14-Tage-Fenster liegt der Wert
# spätestens am Prognosestart vor – keine Leckage.
LAG_DAYS = (HORIZON_DAYS, HORIZON_DAYS + 7, HORIZON_DAYS + 14)
LAG_FEATURES = [f"lag_{days}" for days in LAG_DAYS] + ["mittel_28_bis_lag"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    day_of_year = out["datum"].dt.day_of_year
    out["wochentag"] = out["datum"].dt.day_of_week
    out["heizgradtage"] = (HEATING_BASE_C - out["temperatur_c"]).clip(lower=0)
    # Jahreszeit zyklisch kodiert, damit 31.12. und 01.01. benachbart sind
    out["jahr_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["jahr_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["ist_gas"] = (out["energietraeger"] == "Gas").astype(int)
    out["gruppe_id"] = out["gruppe_id"].astype("category")
    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Verbrauch vor 14/21/28 Tagen und 28-Tage-Mittel bis 14 Tage vor dem Tag."""
    out = df.sort_values(["gruppe_id", "datum"]).copy()
    consumption = out.groupby("gruppe_id", observed=True)["verbrauch_kwh"]
    for days in LAG_DAYS:
        out[f"lag_{days}"] = consumption.shift(days)
    out["mittel_28_bis_lag"] = consumption.transform(
        lambda s: s.rolling(28, min_periods=7).mean().shift(HORIZON_DAYS)
    )
    return out.sort_index()
