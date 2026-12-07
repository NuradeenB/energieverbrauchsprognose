"""Unsicherheit der Zukunftsprognose: gestörtes Wetter, Band je Prognosetag, simulierte Unsicherheit."""

import numpy as np
import pandas as pd
import pytest

from forecast import pipeline
from forecast.config import FORECAST_START, WEATHER_ERROR_C
from forecast.uncertainty import perturb_weather

ORIGIN = pd.Timestamp(FORECAST_START) - pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def future(dataset) -> pd.DataFrame:
    return dataset.future[dataset.future["gruppe_id"].astype(str).isin(["G01", "G05"])]


@pytest.fixture(scope="module")
def forecast(dataset, model_error) -> pd.DataFrame:
    return pipeline.forecast(dataset, ["G01", "G05"], model_error)


def test_groups_of_one_region_share_the_same_weather_error(future):
    simulated = perturb_weather(future, ORIGIN, np.random.default_rng(0), runs=3)
    per_region = simulated.groupby(["lauf", "datum"])["temperatur_c"].nunique()
    assert (per_region == 1).all(), "G01 und G05 (beide Süd) müssen dieselbe Temperatur bekommen"


def test_weather_error_grows_with_forecast_day(future):
    simulated = perturb_weather(future, ORIGIN, np.random.default_rng(0), runs=4000)
    noise = simulated["temperatur_c"] - np.tile(future["temperatur_c"].to_numpy(), 4000)
    spread = noise.groupby(simulated["datum"]).std()
    assert spread.iloc[0] == pytest.approx(WEATHER_ERROR_C[0], rel=0.1)
    assert spread.iloc[-1] == pytest.approx(WEATHER_ERROR_C[1], rel=0.1)


def test_band_contains_forecast_and_widens_over_horizon(forecast):
    assert (forecast["untergrenze_kwh"] < forecast["prognose_kwh"]).all()
    assert (forecast["prognose_kwh"] < forecast["obergrenze_kwh"]).all()
    gas = forecast[forecast["gruppe_id"] == "G05"]
    width = (gas["obergrenze_kwh"] - gas["untergrenze_kwh"]).to_numpy()
    assert width[-1] > 2 * width[0]


def test_expected_error_includes_weather_uncertainty(forecast, model_error):
    """Im November wirkt jedes Grad Wetterfehler voll auf den Gasverbrauch."""
    expected = forecast.groupby("gruppe_id")["simulierte_unsicherheit_kwh"].mean()
    assert expected["G05"] > 2 * model_error.mae["G05"]
    assert expected["G01"] > model_error.mae["G01"]


def test_forecast_is_reproducible(dataset, model_error, forecast):
    pd.testing.assert_frame_equal(pipeline.forecast(dataset, ["G01", "G05"], model_error), forecast)
