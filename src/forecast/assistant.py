"""Beantwortet eine Anfrage in natürlicher Sprache: Eingabe prüfen → Prognose → LLM.

Die Anfrage wird regelbasiert ausgewertet (Gruppen, Datumsangaben), nicht vom LLM.
So kann eine Eingabe das Verhalten des Modells nicht steuern.
"""

import re
from typing import Any

import pandas as pd

from forecast import llm, pipeline
from forecast.config import FORECAST_START, HORIZON_DAYS, NOTABLE_DEVIATION
from forecast.uncertainty import ModelError
from forecast.validation import ForecastError, check_forecast_plausible

GROUP_PATTERN = re.compile(r"\bG\d{2}\b", re.IGNORECASE)
DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})\b")
WEEKDAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]


def answer(question: str, dataset: pipeline.Dataset, error: ModelError) -> dict[str, Any]:
    try:
        groups = parse_request(question)
        forecast = pipeline.forecast(dataset, groups, error)
        return explain(forecast, dataset.history, error)
    except ForecastError as exc:
        return refusal(exc)


def refusal(exc: ForecastError) -> dict[str, Any]:
    """Strukturierte Ablehnung; das LLM wird in diesem Fall nicht aufgerufen."""
    return {"status": "abgelehnt", "typ": exc.typ, "grund": str(exc), "datenreferenzen": []}


def parse_request(question: str) -> list[str]:
    start = pd.Timestamp(FORECAST_START)
    end = start + pd.Timedelta(days=HORIZON_DAYS - 1)
    for token in DATE_PATTERN.findall(question):
        try:
            day = pd.to_datetime(token, dayfirst="." in token)
        except ValueError:
            raise ForecastError("ungueltige_eingabe", f"Ungültiges Datum: {token}.") from None
        if not start <= day <= end:
            raise ForecastError(
                "ungueltige_eingabe",
                f"Datum {token} liegt außerhalb des Prognosezeitraums {start:%d.%m.%Y}–{end:%d.%m.%Y}.",
            )
    return sorted({g.upper() for g in GROUP_PATTERN.findall(question)})


def explain(forecast: pd.DataFrame, history: pd.DataFrame, error: ModelError) -> dict[str, Any]:
    check_forecast_plausible(forecast, history)
    context = build_context(forecast, history, error)
    result = llm.interpret(context)
    references = [f"{g['gruppe_id']}:{d['datum']}" for g in context["gruppen"] for d in g["tage"]]
    return {"status": "ok", "kontext": context, **result, "datenreferenzen": references}


def build_context(forecast: pd.DataFrame, history: pd.DataFrame, error: ModelError) -> dict[str, Any]:
    """Nur die für die Interpretation nötigen, bereits berechneten Werte."""
    groups = []
    for group_id, part in forecast.groupby("gruppe_id"):
        mean = part["prognose_kwh"].mean()
        deviation = (part["prognose_kwh"] / mean - 1) * 100
        recent = _recent_mean(history, group_id, part["datum"].min())
        previous_year = _previous_year_mean(history, group_id, part["datum"])
        notable = deviation.abs() >= NOTABLE_DEVIATION * 100
        groups.append({
            "gruppe_id": group_id,
            "energietraeger": part["energietraeger"].iloc[0],
            "mittel_prognose_kwh": round(mean, 1),
            "mittel_letzte_14_tage_ist_kwh": recent,
            "veraenderung_zu_letzten_14_tagen": _change(mean, recent),
            "mittel_vorjahr_kwh": previous_year,
            "veraenderung_zum_vorjahr": _change(mean, previous_year),
            "zusammenhang_temperatur": _temperature_relation(part),
            "backtest_mae_kwh": error.mae[group_id],
            "erwarteter_fehler_mit_wetterunsicherheit_kwh": round(float(part["erwarteter_fehler_kwh"].mean()), 1),
            "anzahl_auffaellige_tage": int(notable.sum()),
            "tage": [
                {
                    "datum": f"{row.datum:%Y-%m-%d}",
                    "wochentag": WEEKDAYS[row.datum.day_of_week],
                    "prognose_kwh": row.prognose_kwh,
                    "band_80_prozent_kwh": [row.untergrenze_kwh, row.obergrenze_kwh],
                    "temperatur_c": row.temperatur_c,
                    "wochenende": bool(row.wochenende),
                    "feiertag": bool(row.feiertag),
                    "abweichung_prozent": round(dev, 1),
                    "auffaellig": bool(flag),
                }
                for row, dev, flag in zip(part.itertuples(), deviation, notable, strict=True)
            ],
        })
    return {
        "prognosezeitraum_tage": HORIZON_DAYS,
        "band_niveau_prozent": 80,
        "auffaellig_definition": f"Abweichung von mindestens {NOTABLE_DEVIATION:.0%} vom Gruppenmittel der Prognose",
        "gruppen": groups,
    }


def _change(value: float, reference: float | None) -> str:
    if reference is None:
        return "kein Vergleichswert verfügbar"
    percent = (value / reference - 1) * 100
    direction = "höher" if percent > 0 else "niedriger"
    return f"{abs(percent):.1f} % {direction}"


def _temperature_relation(part: pd.DataFrame) -> str:
    correlation = part["prognose_kwh"].corr(part["temperatur_c"])
    if correlation <= -0.5:
        return "kältere Tage fallen mit höheren Prognosewerten zusammen"
    if correlation >= 0.5:
        return "wärmere Tage fallen mit höheren Prognosewerten zusammen"
    return "kein deutlicher Zusammenhang mit der Temperatur in diesem Zeitraum"


def _recent_mean(history: pd.DataFrame, group_id: str, start: pd.Timestamp) -> float | None:
    window = (history["gruppe_id"] == group_id) & history["datum"].between(start - pd.Timedelta(days=14), start)
    return _rounded_mean(history.loc[window, "verbrauch_kwh"])


def _previous_year_mean(history: pd.DataFrame, group_id: str, dates: pd.Series) -> float | None:
    last_year = dates - pd.DateOffset(years=1)
    mask = (history["gruppe_id"] == group_id) & history["datum"].isin(last_year)
    return _rounded_mean(history.loc[mask, "verbrauch_kwh"])


def _rounded_mean(values: pd.Series) -> float | None:
    """Mittelwert oder None, wenn keine gültigen Werte vorliegen (kein NaN im LLM-Kontext)."""
    return None if values.dropna().empty else round(float(values.mean()), 1)
