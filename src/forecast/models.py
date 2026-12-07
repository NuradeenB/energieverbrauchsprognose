"""Prognoseverfahren mit identischer Schnittstelle: fit(history) → predict(frame)."""

from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from forecast.features import FEATURES

BASELINE_NAME = "Wochentagsmittel der letzten 4 Wochen"


class Forecaster(Protocol):
    def fit(self, history: pd.DataFrame) -> "Forecaster": ...
    def predict(self, frame: pd.DataFrame) -> np.ndarray: ...


class WeekdayBaseline:
    """Prognose = Mittel der letzten vier gleichen Wochentage vor dem Prognosestart."""

    def fit(self, history: pd.DataFrame) -> "WeekdayBaseline":
        cutoff = history["datum"].max() - pd.Timedelta(days=27)
        recent = history[history["datum"] >= cutoff]
        self._means = recent.groupby(
            [recent["gruppe_id"].astype(str), recent["datum"].dt.day_of_week]
        )["verbrauch_kwh"].mean()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        keys = zip(frame["gruppe_id"].astype(str), frame["datum"].dt.day_of_week, strict=True)
        return np.array([self._means.get(key, np.nan) for key in keys])


class ConsumptionModel:
    """Ein globales Gradient-Boosting-Modell über alle Gruppen."""

    def __init__(self, features: list[str] = FEATURES, num_leaves: int = 15,
                 n_estimators: int = 400, random_state: int = 0):
        self.features = features
        self._model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.03,
            num_leaves=num_leaves,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=1,  # kleine Datenmenge: Thread-Overhead wäre größer als der Gewinn
            verbose=-1,
        )

    def fit(self, history: pd.DataFrame) -> "ConsumptionModel":
        train = history.dropna(subset=["verbrauch_kwh"])
        self._model.fit(train[self.features], train["verbrauch_kwh"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self._model.predict(frame[self.features])


class LinearModel:
    """Ridge-Regression je Gruppe.

    Verbrauch = Grundlast + a·Temperatur + b·Heizgradtage + Kalendereffekte.
    Temperatur und Heizgradtage zusammen ergeben eine Gerade mit Knick bei der
    Heizgrenze (15 °C) – der zentrale Zusammenhang in den Daten.
    """

    COLUMNS = ("heizgradtage", "temperatur_c", "feiertag", "jahr_sin", "jahr_cos")  # Wochenende steckt in Sa/So
    WEEKDAYS = ("mo", "di", "mi", "do", "fr", "sa", "so")

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, history: pd.DataFrame) -> "LinearModel":
        train = history.dropna(subset=["verbrauch_kwh"])
        self._models = {
            group: Ridge(alpha=self.alpha).fit(self._design(part), part["verbrauch_kwh"])
            for group, part in train.groupby(train["gruppe_id"].astype(str))
        }
        return self

    def coefficients(self) -> pd.DataFrame:
        """Gelernte Effekte je Gruppe in kWh (Wochentage regularisiert, relativ zueinander lesen)."""
        names = [*self.COLUMNS, *(f"wochentag_{day}" for day in self.WEEKDAYS)]
        table = pd.DataFrame({g: m.coef_ for g, m in self._models.items()}, index=names).T
        table.insert(0, "grundlast", [m.intercept_ for m in self._models.values()])
        return table

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        result = pd.Series(np.nan, index=frame.index)
        for group, part in frame.groupby(frame["gruppe_id"].astype(str)):
            result[part.index] = self._models[group].predict(self._design(part))
        return result.to_numpy()

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        weekday = np.eye(7)[frame["wochentag"].to_numpy()]
        return np.column_stack([frame[list(self.COLUMNS)].to_numpy(dtype=float), weekday])
