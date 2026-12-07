"""Unsicherheit einer Prognose: Modellfehler + Wetterprognosefehler (Monte-Carlo-Simulation).

Je Simulationslauf wird die Temperatur der Wetterprognose gestört (Fehler wächst mit dem
Prognosetag, gleiche Störung für alle Gruppen einer Region), das Modell rechnet damit eine
Prognose, und ein zufällig gezogener Backtest-Fehler der Gruppe kommt hinzu. Aus allen Läufen
ergeben sich das nominale 80-%-Band je Tag und die simulierte Unsicherheit (mittlere absolute Abweichung).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast.config import BAND_QUANTILES, HORIZON_DAYS, UNCERTAINTY_RUNS, WEATHER_ERROR_C
from forecast.features import add_features
from forecast.models import Forecaster


@dataclass(frozen=True)
class ModelError:
    """Gemessene Modellfehler je Gruppe (Ist − Prognose, mit gemessener Temperatur)."""

    residuals: dict[str, np.ndarray]
    mae: dict[str, float]

    @classmethod
    def from_backtest(cls, predictions: pd.DataFrame, mae: dict[str, float]) -> "ModelError":
        residual = predictions["ist_kwh"] - predictions["modell_kwh"]
        pools = {group: values.to_numpy() for group, values in residual.groupby(predictions["gruppe_id"])}
        return cls(residuals=pools, mae=mae)


def weather_sigma(horizon_days: np.ndarray) -> np.ndarray:
    """Standardabweichung des Temperaturfehlers je Prognosetag (linear von Tag 1 bis Tag 14)."""
    return np.interp(horizon_days, [1, HORIZON_DAYS], WEATHER_ERROR_C)


def perturb_weather(frame: pd.DataFrame, origin: pd.Timestamp, rng: np.random.Generator, runs: int = 1) -> pd.DataFrame:
    """`runs` Kopien von `frame` mit gestörter Temperatur; Spalte `lauf` nummeriert die Kopien.

    Eine Störung je Region und Tag – Gruppen derselben Region teilen sich das Wetter.
    """
    keys = frame["region"].astype(str) + "|" + frame["datum"].dt.strftime("%Y-%m-%d")
    codes, unique_keys = pd.factorize(keys)
    _, first_rows = np.unique(codes, return_index=True)
    sigma = weather_sigma((frame["datum"].iloc[first_rows] - origin).dt.days.to_numpy())

    noise = rng.normal(0.0, sigma, size=(runs, len(unique_keys)))[:, codes].ravel()
    stacked = pd.concat([frame] * runs, ignore_index=True)
    stacked["lauf"] = np.repeat(np.arange(runs), len(frame))
    stacked["temperatur_c"] = stacked["temperatur_c"].to_numpy() + noise
    return add_features(stacked.assign(gruppe_id=stacked["gruppe_id"].astype(str)))


def prediction_interval(model: Forecaster, frame: pd.DataFrame, point: np.ndarray, error: ModelError,
                        origin: pd.Timestamp, rng: np.random.Generator, runs: int = UNCERTAINTY_RUNS) -> pd.DataFrame:
    """Band (10./90. Perzentil) und simulierte Unsicherheit je Zeile von `frame` (Prognose ab `origin`)."""
    simulated = perturb_weather(frame, origin, rng, runs)
    outcomes = np.array(model.predict(simulated), dtype=float).reshape(runs, len(frame))  # beschreibbare Kopie

    groups = frame["gruppe_id"].astype(str).to_numpy()
    for group in np.unique(groups):
        columns = groups == group
        outcomes[:, columns] += rng.choice(error.residuals[group], size=(runs, columns.sum()))

    lower, upper = np.quantile(outcomes, BAND_QUANTILES, axis=0)
    return pd.DataFrame({
        "untergrenze_kwh": lower,
        "obergrenze_kwh": upper,
        "simulierte_unsicherheit_kwh": np.abs(outcomes - point).mean(axis=0),
    }, index=frame.index)
