"""Datenleckage: Kein Verfahren darf Information nutzen, die am Prognosestart unbekannt ist."""

import numpy as np
import pandas as pd

from forecast import backtest, evaluation
from forecast.config import HORIZON_DAYS
from forecast.features import FEATURES, LAG_FEATURES, add_features, add_lag_features


def test_production_features_do_not_use_consumption(dataset):
    assert "verbrauch_kwh" not in FEATURES
    frame = pd.concat([dataset.history, dataset.future])
    shuffled = frame.assign(verbrauch_kwh=np.random.default_rng(0).permutation(frame["verbrauch_kwh"].to_numpy()))
    pd.testing.assert_frame_equal(add_features(frame)[FEATURES], add_features(shuffled)[FEATURES])


def test_lag_features_only_use_values_at_least_horizon_days_old(dataset):
    history = dataset.history[dataset.history["gruppe_id"] == "G01"].copy()
    cutoff = pd.Timestamp("2025-06-01")
    altered = history.copy()
    altered.loc[altered["datum"] > cutoff, "verbrauch_kwh"] *= 10

    known = history["datum"] <= cutoff + pd.Timedelta(days=HORIZON_DAYS)
    before = add_lag_features(history).loc[known, LAG_FEATURES]
    after = add_lag_features(altered).loc[known, LAG_FEATURES]
    pd.testing.assert_frame_equal(before, after)


def test_backtest_ignores_data_after_each_window(dataset):
    history = dataset.history[dataset.history["datum"] <= "2025-03-31"]
    window_origins = backtest.origins(history)
    altered = history.copy()
    after_last_window = altered["datum"] > window_origins[-1] + pd.Timedelta(days=HORIZON_DAYS)
    altered.loc[after_last_window, "verbrauch_kwh"] *= 5

    model = {"modell": evaluation.CANDIDATES[evaluation.PRODUCTION].make}
    original = backtest.run_backtest(history, window_origins, model)
    changed = backtest.run_backtest(altered, window_origins, model)
    pd.testing.assert_series_equal(original["modell_kwh"], changed["modell_kwh"])


def test_validation_and_holdout_are_disjoint_and_ordered(dataset):
    validation, holdout = backtest.split_origins(dataset.history)
    last_validation_day = validation[-1] + pd.Timedelta(days=HORIZON_DAYS)
    assert last_validation_day <= holdout[0], "Validierungs-Testtage dürfen nicht in den Holdout reichen"


def test_model_selection_never_sees_holdout(dataset, monkeypatch):
    seen = []
    original = backtest.run_backtest

    def spy(history, window_origins, forecasters):
        seen.extend(window_origins)
        return original(history, window_origins, forecasters)

    monkeypatch.setattr(backtest, "run_backtest", spy)
    evaluation.select_model(dataset.history)
    evaluation.robustness(dataset.history)

    _, holdout = backtest.split_origins(dataset.history)
    assert seen and max(seen) < holdout[0]
