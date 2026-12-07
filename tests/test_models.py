"""Bausteine mit bekannten Rechenbeispielen: Kennzahlen, Baseline, lineares Modell, Band."""

import numpy as np
import pandas as pd
import pytest

from forecast import backtest
from forecast.features import add_features
from forecast.models import LinearModel, WeekdayBaseline


def test_error_metrics_known_example():
    actual = pd.Series([1000.0, 1000.0, 1000.0])
    predicted = pd.Series([950.0, 1020.0, 1100.0])
    assert backtest.error_metrics(actual, predicted) == {"mae": 56.7, "rmse": 65.6, "mape_prozent": 5.67}


def test_baseline_uses_last_four_weekdays():
    days = pd.date_range("2025-01-01", periods=35)
    history = pd.DataFrame({"datum": days, "gruppe_id": "G01", "verbrauch_kwh": np.arange(35, dtype=float)})
    target = pd.DataFrame({"datum": [days[-1] + pd.Timedelta(days=7)], "gruppe_id": ["G01"]})
    # gleiche Wochentage in den letzten 28 Tagen: Index 13, 20, 27, 34
    assert WeekdayBaseline().fit(history).predict(target)[0] == pytest.approx(23.5)


def test_linear_model_recovers_heating_effect():
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", periods=730)
    temperature = 10 + 10 * np.sin(2 * np.pi * days.day_of_year / 365.25) + rng.normal(0, 3, len(days))
    frame = add_features(pd.DataFrame({
        "datum": days, "gruppe_id": "G05", "energietraeger": "Gas", "temperatur_c": temperature,
        "wochenende": (days.day_of_week >= 5).astype(int), "feiertag": 0,
    }))
    frame["verbrauch_kwh"] = 800 + 150 * frame["heizgradtage"] + rng.normal(0, 10, len(days))

    model = LinearModel().fit(frame)
    assert model.coefficients().at["G05", "heizgradtage"] == pytest.approx(150, abs=5)
    assert np.abs(model.predict(frame) - frame["verbrauch_kwh"]).mean() < 15


def test_band_coverage_counts_values_inside_band():
    predictions = pd.DataFrame({
        "gruppe_id": ["G01"] * 4, "ist_kwh": [100.0, 105.0, 111.0, 89.0], "modell_kwh": [100.0] * 4,
    })
    bands = pd.DataFrame({0.1: [-10.0], 0.9: [10.0]}, index=["G01"])
    assert backtest.band_coverage(predictions, "modell", bands)["G01"] == 0.5
