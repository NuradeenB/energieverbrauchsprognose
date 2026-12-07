"""Modellauswahl und Ergebnisqualität."""

import pandas as pd
import pytest

from forecast import evaluation
from forecast.config import REQUIRED_GROUPS


def _table(maes: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"gruppe": "gesamt", "verfahren": k, "mae": v} for k, v in maes.items()])


@pytest.mark.parametrize(("maes", "expected"), [
    ({"lgbm": 100.0, "ridge": 100.5, "lgbm_lags": 120.0}, "ridge"),  # gleichwertig → einfacher
    ({"lgbm": 100.0, "ridge": 102.0, "lgbm_lags": 120.0}, "lgbm"),   # deutlich besser → genauer
    ({"lgbm": 100.0, "ridge": 95.0, "lgbm_lags": 90.0}, "lgbm_lags"),
])
def test_choose_prefers_simpler_model_within_tolerance(maes, expected):
    assert evaluation.choose(_table(maes)) == expected


def test_selection_confirms_production_model(dataset):
    _, chosen = evaluation.select_model(dataset.history)
    assert chosen == evaluation.PRODUCTION


def test_production_model_beats_baseline_on_holdout(final):
    mae = final.summary.set_index(["gruppe", "verfahren"])["mae"]
    for group in (*REQUIRED_GROUPS, "gesamt"):
        assert mae[(group, "modell")] < mae[(group, "baseline")]


def test_band_is_reasonably_calibrated_on_holdout(final):
    # ~95 Holdout-Tage je Gruppe: Standardfehler einer 80-%-Quote ≈ 4 Prozentpunkte
    for group in REQUIRED_GROUPS:
        assert 0.65 <= final.coverage[group] <= 0.95


@pytest.fixture(scope="module")
def weather(dataset, final) -> pd.DataFrame:
    return evaluation.weather_sensitivity(dataset.history, final.validation)


def test_weather_error_increases_forecast_error(weather):
    assert (weather["mae_mit_prognosefehler"] >= weather["mae_gemessene_temperatur"]).all()


def test_band_with_weather_uncertainty_is_calibrated_on_holdout(weather):
    """Band mit Wetterunsicherheit, geprüft gegen echte Werte bei simulierter fehlerhafter Wetterprognose."""
    for group in REQUIRED_GROUPS:
        assert 0.65 <= weather.at[group, "band_trefferquote_mit_wetterfehler"] <= 0.95
