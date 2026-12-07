"""Prüfungen vor dem Modell (Eingaben) und vor dem LLM (Prognoseergebnis)."""

import pandas as pd

from forecast.config import FORECAST_START, HORIZON_DAYS

# Prognosen außerhalb dieses Vielfachen des historischen Bereichs gelten als unplausibel
PLAUSIBLE_LOW_FACTOR = 0.5
PLAUSIBLE_HIGH_FACTOR = 1.5


class ForecastError(Exception):
    """Fachlicher Fehler mit Typ: "ungueltige_eingabe", "fehlende_daten" oder "unplausibel"."""

    def __init__(self, typ: str, message: str):
        super().__init__(message)
        self.typ = typ


def check_groups(groups: list[str], available: set[str]) -> None:
    if not groups:
        raise ForecastError("ungueltige_eingabe", "Keine Verbrauchergruppe angegeben (z. B. G01).")
    unknown = sorted(set(groups) - available)
    if unknown:
        raise ForecastError(
            "ungueltige_eingabe",
            f"Unbekannte Gruppe(n): {', '.join(unknown)}. Verfügbar: {', '.join(sorted(available))}.",
        )


def check_forecast_inputs(future: pd.DataFrame) -> None:
    """Wetter- und Kalenderwerte müssen für jeden Prognosetag vollständig sein."""
    required = ["temperatur_c", "wochenende", "feiertag"]
    missing = future[future[required].isna().any(axis=1)]
    if not missing.empty:
        cases = ", ".join(f"{r.gruppe_id} {r.datum:%Y-%m-%d}" for r in missing.itertuples())
        raise ForecastError("fehlende_daten", f"Wetterprognose unvollständig für: {cases}.")

    expected = set(pd.date_range(FORECAST_START, periods=HORIZON_DAYS))
    for group, dates in future.groupby(future["gruppe_id"].astype(str))["datum"]:
        if len(dates) != HORIZON_DAYS or set(dates) != expected:
            raise ForecastError(
                "fehlende_daten",
                f"Wetterprognose für {group} deckt nicht genau {FORECAST_START} + {HORIZON_DAYS} Tage ab.",
            )


def check_forecast_plausible(forecast: pd.DataFrame, history: pd.DataFrame) -> None:
    """Stoppt, bevor eine fehlerhafte Prognose interpretiert wird."""
    if forecast["prognose_kwh"].isna().any():
        raise ForecastError("unplausibel", "Prognose enthält fehlende Werte.")

    bounds = history.groupby(history["gruppe_id"].astype(str))["verbrauch_kwh"].agg(["min", "max"])
    for row in forecast.itertuples():
        low = bounds.at[row.gruppe_id, "min"] * PLAUSIBLE_LOW_FACTOR
        high = bounds.at[row.gruppe_id, "max"] * PLAUSIBLE_HIGH_FACTOR
        if not low <= row.prognose_kwh <= high:
            raise ForecastError(
                "unplausibel",
                f"Prognose {row.prognose_kwh:.0f} kWh für {row.gruppe_id} am {row.datum:%Y-%m-%d} "
                f"liegt außerhalb des plausiblen Bereichs ({low:.0f}–{high:.0f} kWh).",
            )
