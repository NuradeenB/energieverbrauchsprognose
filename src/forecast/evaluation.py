"""Modellauswahl und finale Bewertung.

Ablauf (keine Information aus dem Holdout fließt in eine Entscheidung):
  1. Modellauswahl: alle Kandidaten auf den Validierungsfenstern; Kriterium MAE
     über die Pflichtgruppen. Liegen Kandidaten innerhalb TIE_TOLERANCE, gewinnt
     der einfachere.
  2. Robustheit: Produktionsmodell mit abweichenden Hyperparametern (Validierung).
  3. Finale Bewertung: Baseline vs. Produktionsmodell auf dem Holdout.
  4. Kalibrierung: Band aus Validierungsfehlern, Trefferquote auf dem Holdout.
  5. Wetter-Sensitivität: Holdout mit simulierter, fehlerhafter Wetterprognose – Fehler und
     Trefferquote des Bands mit Wetterunsicherheit (uncertainty.py).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast import backtest
from forecast.config import HORIZON_DAYS, REQUIRED_GROUPS, SENSITIVITY_RUNS
from forecast.features import FEATURES, LAG_FEATURES, add_lag_features
from forecast.models import ConsumptionModel, Forecaster, LinearModel, WeekdayBaseline
from forecast.uncertainty import ModelError, perturb_weather, prediction_interval

TIE_TOLERANCE = 0.01  # 1 % MAE-Unterschied gilt als gleichwertig
PRODUCTION = "ridge"  # Ergebnis von select_model(); ein Test sichert die Übereinstimmung


@dataclass(frozen=True)
class Candidate:
    name: str
    complexity: int  # kleiner = einfacher; entscheidet bei Gleichstand
    make: Callable[[], Forecaster]


CANDIDATES = {
    "ridge": Candidate("Ridge-Regression je Gruppe (Wetter + Kalender)", 1, LinearModel),
    "lgbm": Candidate("LightGBM global (Wetter + Kalender)", 2, ConsumptionModel),
    "lgbm_lags": Candidate("LightGBM + Verbrauchs-Lags", 3,
                           lambda: ConsumptionModel(features=FEATURES + LAG_FEATURES)),
}
# Robustheit des Produktionsmodells: Regularisierungsstärke variieren
ROBUSTNESS_VARIANTS = {
    "ridge_alpha_0.1": lambda: LinearModel(alpha=0.1),
    "ridge_alpha_1": lambda: LinearModel(alpha=1.0),
    "ridge_alpha_10": lambda: LinearModel(alpha=10.0),
    "ridge_alpha_100": lambda: LinearModel(alpha=100.0),
}
MODEL_NAME = CANDIDATES[PRODUCTION].name


@dataclass
class FinalEvaluation:
    validation: pd.DataFrame       # Prognosen je Testtag, Validierungsfenster
    holdout: pd.DataFrame          # Prognosen je Testtag, Holdout-Fenster
    summary: pd.DataFrame          # Kennzahlen auf dem Holdout
    validation_summary: pd.DataFrame
    coverage: pd.Series            # Trefferquote des Validierungsbands im Holdout (gemessenes Wetter)
    model_error: ModelError        # Fehlerpool aller Fenster + Holdout-MAE – für die Zukunftsprognose


def select_model(history: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    validation, _ = backtest.split_origins(history)
    forecasters = {"baseline": WeekdayBaseline, **{k: c.make for k, c in CANDIDATES.items()}}
    predictions = backtest.run_backtest(add_lag_features(history), validation, forecasters)
    table = backtest.summarize(predictions, REQUIRED_GROUPS, list(forecasters))
    return table, choose(table)


def choose(table: pd.DataFrame) -> str:
    overall = table[(table["gruppe"] == "gesamt") & table["verfahren"].isin(CANDIDATES)]
    best = overall["mae"].min()
    tied = overall[overall["mae"] <= best * (1 + TIE_TOLERANCE)]
    return min(tied["verfahren"], key=lambda key: CANDIDATES[key].complexity)


def robustness(history: pd.DataFrame) -> pd.DataFrame:
    validation, _ = backtest.split_origins(history)
    predictions = backtest.run_backtest(history, validation, ROBUSTNESS_VARIANTS)
    return backtest.summarize(predictions, REQUIRED_GROUPS, list(ROBUSTNESS_VARIANTS))


def final_evaluation(history: pd.DataFrame) -> FinalEvaluation:
    validation_origins, holdout_origins = backtest.split_origins(history)
    forecasters = {"baseline": WeekdayBaseline, "modell": CANDIDATES[PRODUCTION].make}
    predictions = backtest.run_backtest(history, validation_origins.append(holdout_origins), forecasters)
    is_holdout = predictions["origin"].isin(holdout_origins)
    validation, holdout = predictions[~is_holdout], predictions[is_holdout]

    validation_bands = backtest.residual_bands(validation, "modell")
    all_groups = tuple(sorted(holdout["gruppe_id"].unique()))
    per_group = backtest.summarize(holdout, all_groups, ["modell"])
    per_group = per_group[per_group["gruppe"] != "gesamt"]

    return FinalEvaluation(
        validation=validation,
        holdout=holdout,
        summary=backtest.summarize(holdout, REQUIRED_GROUPS, list(forecasters)),
        validation_summary=backtest.summarize(validation, REQUIRED_GROUPS, list(forecasters)),
        coverage=backtest.band_coverage(holdout, "modell", validation_bands),
        model_error=ModelError.from_backtest(
            predictions, mae=dict(zip(per_group["gruppe"], per_group["mae"], strict=True))
        ),
    )


def weather_sensitivity(history: pd.DataFrame, validation: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Holdout mit simulierter Wetterprognose statt gemessener Temperatur.

    Je Holdout-Fenster werden SENSITIVITY_RUNS fehlerhafte Wetterprognosen gezogen. Gemessen werden der
    MAE mit gemessener bzw. prognostizierter Temperatur und die Trefferquote des Bands, das die
    Wetterunsicherheit enthält. Der Fehlerpool für das Band stammt nur aus der Validierung.
    """
    _, holdout_origins = backtest.split_origins(history)
    error = ModelError.from_backtest(validation, mae={})
    rng = np.random.default_rng(seed)
    rows = []
    for origin in holdout_origins:
        model = CANDIDATES[PRODUCTION].make().fit(history[history["datum"] <= origin])
        end = origin + pd.Timedelta(days=HORIZON_DAYS)
        test = history[(history["datum"] > origin) & (history["datum"] <= end)].dropna(subset=["verbrauch_kwh"])
        actual = test["verbrauch_kwh"].to_numpy()
        exact = np.abs(actual - model.predict(test))

        for _, weather_forecast in perturb_weather(test, origin, rng, SENSITIVITY_RUNS).groupby("lauf"):
            point = model.predict(weather_forecast)
            band = prediction_interval(model, weather_forecast, point, error, origin, rng)
            lower, upper = band["untergrenze_kwh"].to_numpy(), band["obergrenze_kwh"].to_numpy()
            rows.append(pd.DataFrame({
                "gruppe_id": test["gruppe_id"].astype(str).to_numpy(),
                "exakt": exact,
                "verrauscht": np.abs(actual - point),
                "im_band": (lower <= actual) & (actual <= upper),
            }))

    errors = pd.concat(rows)
    table = errors.groupby("gruppe_id")[["exakt", "verrauscht", "im_band"]].mean()
    table.loc["gesamt"] = errors[errors["gruppe_id"].isin(REQUIRED_GROUPS)][["exakt", "verrauscht", "im_band"]].mean()
    return table.round({"exakt": 1, "verrauscht": 1, "im_band": 3}).rename(columns={
        "exakt": "mae_gemessene_temperatur",
        "verrauscht": "mae_mit_prognosefehler",
        "im_band": "band_trefferquote_mit_wetterfehler",
    })
