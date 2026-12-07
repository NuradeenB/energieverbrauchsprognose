"""Zeitlich korrekte Evaluation (Rolling Origin).

Für jeden Prognosestart (origin) wird nur mit Daten bis zu diesem Tag trainiert
und die folgenden 14 Tage vorhergesagt. Die Fenster werden geteilt in
  - Validierung: Modellauswahl und Kalibrierung des Unsicherheitsbands
  - Holdout:     die letzten Fenster, ausschließlich für die finale Bewertung
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from forecast.config import BAND_QUANTILES, FIRST_ORIGIN, HOLDOUT_WINDOWS, HORIZON_DAYS
from forecast.models import Forecaster


def origins(history: pd.DataFrame) -> pd.DatetimeIndex:
    last_origin = history["datum"].max() - pd.Timedelta(days=HORIZON_DAYS)
    return pd.date_range(FIRST_ORIGIN, last_origin, freq=f"{HORIZON_DAYS}D")


def split_origins(history: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(Validierung, Holdout) – Holdout sind die zeitlich letzten Fenster."""
    all_origins = origins(history)
    return all_origins[:-HOLDOUT_WINDOWS], all_origins[-HOLDOUT_WINDOWS:]


def run_backtest(
    history: pd.DataFrame,
    window_origins: pd.DatetimeIndex,
    forecasters: dict[str, Callable[[], Forecaster]],
) -> pd.DataFrame:
    """Eine Zeile je Testtag; je Verfahren eine Spalte `<name>_kwh`.

    Bewertet werden nur Tage mit gültigem Ist-Wert (fehlende Werte und
    markierte Ausreißer sind in `history` bereits NULL).
    """
    windows = []
    for origin in window_origins:
        train = history[history["datum"] <= origin]
        end = origin + pd.Timedelta(days=HORIZON_DAYS)
        test = history[(history["datum"] > origin) & (history["datum"] <= end)]
        test = test.dropna(subset=["verbrauch_kwh"])

        window = pd.DataFrame({
            "origin": origin,
            "gruppe_id": test["gruppe_id"].astype(str).to_numpy(),
            "datum": test["datum"].to_numpy(),
            "ist_kwh": test["verbrauch_kwh"].to_numpy(),
        })
        for name, make in forecasters.items():
            window[f"{name}_kwh"] = make().fit(train).predict(test)
        windows.append(window)
    return pd.concat(windows, ignore_index=True)


def error_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    error = actual - predicted
    return {
        "mae": round(float(error.abs().mean()), 1),
        "rmse": round(float(np.sqrt((error**2).mean())), 1),
        "mape_prozent": round(float((error.abs() / actual).mean() * 100), 2),
    }


def summarize(predictions: pd.DataFrame, groups: tuple[str, ...], methods: list[str]) -> pd.DataFrame:
    """Kennzahlen je Gruppe und Verfahren sowie über alle übergebenen Gruppen ("gesamt")."""
    rows = []
    for group in (*groups, "gesamt"):
        selected = list(groups) if group == "gesamt" else [group]
        part = predictions[predictions["gruppe_id"].isin(selected)]
        for method in methods:
            rows.append({"gruppe": group, "verfahren": method,
                         **error_metrics(part["ist_kwh"], part[f"{method}_kwh"])})
    return pd.DataFrame(rows)


def residual_bands(predictions: pd.DataFrame, method: str) -> pd.DataFrame:
    """Empirisches Band je Gruppe aus den Fehlern (Ist − Prognose); Spalten = BAND_QUANTILES."""
    residual = predictions["ist_kwh"] - predictions[f"{method}_kwh"]
    return residual.groupby(predictions["gruppe_id"]).quantile(list(BAND_QUANTILES)).unstack()


def band_coverage(predictions: pd.DataFrame, method: str, bands: pd.DataFrame) -> pd.Series:
    """Anteil der Ist-Werte innerhalb des Bands je Gruppe (Soll: 0,8)."""
    low, high = BAND_QUANTILES
    forecast = predictions[f"{method}_kwh"]
    lower = forecast + predictions["gruppe_id"].map(bands[low])
    upper = forecast + predictions["gruppe_id"].map(bands[high])
    inside = predictions["ist_kwh"].between(lower, upper)
    return inside.groupby(predictions["gruppe_id"]).mean()
