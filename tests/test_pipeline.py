"""Zukunftsprognose: Pflichtformat und Prüfregeln."""

from dataclasses import replace

import pandas as pd
import pytest

from forecast import pipeline
from forecast.config import FORECAST_START, HORIZON_DAYS, REQUIRED_GROUPS
from forecast.plots import plot_forecast
from forecast.validation import ForecastError, check_forecast_plausible


def test_forecast_has_required_format(dataset, model_error):
    forecast = pipeline.forecast(dataset, list(REQUIRED_GROUPS), model_error)
    expected_days = pd.date_range(FORECAST_START, periods=HORIZON_DAYS)

    assert len(forecast) == len(REQUIRED_GROUPS) * HORIZON_DAYS
    assert not forecast.duplicated(["gruppe_id", "datum"]).any()
    for group in REQUIRED_GROUPS:
        assert list(forecast.loc[forecast["gruppe_id"] == group, "datum"]) == list(expected_days)
    assert (forecast["prognose_kwh"] > 0).all()
    assert (forecast["untergrenze_kwh"] < forecast["prognose_kwh"]).all()
    assert (forecast["prognose_kwh"] < forecast["obergrenze_kwh"]).all()


def test_missing_weather_is_rejected(dataset, model_error):
    future = dataset.future.copy()
    future.loc[future["gruppe_id"] == "G05", "temperatur_c"] = None
    with pytest.raises(ForecastError) as error:
        pipeline.forecast(replace(dataset, future=future), ["G05"], model_error)
    assert error.value.typ == "fehlende_daten"


def test_group_without_any_weather_rows_is_rejected(dataset, model_error):
    """Regressionstest: fehlten alle Zukunftszeilen einer Gruppe, fiel sie still aus dem Ergebnis."""
    future = dataset.future[dataset.future["gruppe_id"] != "G05"]
    with pytest.raises(ForecastError) as error:
        pipeline.forecast(replace(dataset, future=future), ["G01", "G05"], model_error)
    assert error.value.typ == "fehlende_daten"
    assert "G05" in str(error.value)


def test_incomplete_other_group_does_not_block_request(dataset, model_error):
    future = dataset.future.copy()
    future.loc[future["gruppe_id"] == "G02", "temperatur_c"] = None
    forecast = pipeline.forecast(replace(dataset, future=future), ["G05"], model_error)
    assert set(forecast["gruppe_id"]) == {"G05"} and len(forecast) == HORIZON_DAYS


@pytest.mark.parametrize("change", ["tag_fehlt", "verschoben", "doppelt"])
def test_weather_forecast_for_wrong_period_is_rejected(dataset, model_error, change):
    future = dataset.future[dataset.future["gruppe_id"] == "G01"].copy()
    if change == "tag_fehlt":
        future = future.iloc[1:]
    elif change == "verschoben":
        future["datum"] += pd.Timedelta(days=1)
    else:
        future = pd.concat([future, future.iloc[[0]]])
    with pytest.raises(ForecastError) as error:
        pipeline.forecast(replace(dataset, future=future), ["G01"], model_error)
    assert error.value.typ == "fehlende_daten"


def test_plot_works_for_single_group(dataset, model_error, tmp_path):
    plot_forecast(dataset.history, pipeline.forecast(dataset, ["G05"], model_error), tmp_path / "g05.png")
    assert (tmp_path / "g05.png").stat().st_size > 0


@pytest.mark.parametrize("value", [-50.0, 99_999.0, float("nan")])
def test_implausible_forecast_is_rejected(dataset, model_error, value):
    forecast = pipeline.forecast(dataset, ["G01"], model_error)
    forecast.loc[0, "prognose_kwh"] = value
    with pytest.raises(ForecastError) as error:
        check_forecast_plausible(forecast, dataset.history)
    assert error.value.typ == "unplausibel"
