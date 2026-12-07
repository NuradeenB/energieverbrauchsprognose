"""Ablauf von den Rohdaten bis zu den Ergebnisdateien."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast import backtest, data
from forecast.config import FORECAST_START, REQUIRED_GROUPS, RESULTS_DIR, UNCERTAINTY_RUNS, WEATHER_ERROR_C
from forecast.evaluation import CANDIDATES, MODEL_NAME, PRODUCTION, FinalEvaluation
from forecast.features import add_features
from forecast.models import BASELINE_NAME
from forecast.uncertainty import ModelError, prediction_interval
from forecast.validation import check_forecast_inputs, check_forecast_plausible, check_groups, complete_groups


@dataclass
class Dataset:
    history: pd.DataFrame
    future: pd.DataFrame

    @property
    def groups(self) -> set[str]:
        return set(self.history["gruppe_id"].astype(str))


def load_dataset() -> Dataset:
    frame = add_features(data.load_model_input(data.connect()))
    return Dataset(
        history=frame[~frame["ist_prognose"]].reset_index(drop=True),
        future=frame[frame["ist_prognose"]].reset_index(drop=True),
    )


def forecast(dataset: Dataset, groups: list[str], error: ModelError, seed: int = 0) -> pd.DataFrame:
    """14-Tage-Prognose des Produktionsmodells.

    Band (80 %) und simulierte Unsicherheit je Tag enthalten Modell- und Wetterprognosefehler (uncertainty.py).
    Simuliert wird für alle Gruppen mit vollständigen Eingaben, damit das Band einer Gruppe nicht von der
    Auswahl abhängt.
    """
    check_groups(groups, dataset.groups)
    check_forecast_inputs(dataset.future, groups)
    future = dataset.future[dataset.future["gruppe_id"].astype(str).isin(complete_groups(dataset.future))]

    model = CANDIDATES[PRODUCTION].make().fit(dataset.history)
    point = model.predict(future)
    origin = pd.Timestamp(FORECAST_START) - pd.Timedelta(days=1)
    spread = prediction_interval(model, future, point, error, origin, np.random.default_rng(seed))

    result = future[["gruppe_id", "energietraeger", "datum", "temperatur_c", "wochenende", "feiertag"]].copy()
    result["gruppe_id"] = result["gruppe_id"].astype(str)
    result["prognose_kwh"] = np.asarray(point).round(1)
    result[spread.columns] = spread.round(1)
    result = result[result["gruppe_id"].isin(groups)]

    check_forecast_plausible(result, dataset.history)
    return result.reset_index(drop=True)


def write_results(forecast_frame: pd.DataFrame, final: FinalEvaluation) -> None:
    """Pflichtdateien ergebnisse.csv und metrics.json (Kennzahlen aus dem Holdout)."""
    RESULTS_DIR.mkdir(exist_ok=True)

    submission = forecast_frame[["gruppe_id", "datum", "prognose_kwh"]].assign(modell=MODEL_NAME)
    submission["datum"] = submission["datum"].dt.strftime("%Y-%m-%d")
    submission.to_csv(RESULTS_DIR / "ergebnisse.csv", index=False, encoding="utf-8")

    holdout = final.summary[final.summary["gruppe"] == "gesamt"].set_index("verfahren")
    validation_origins = final.validation["origin"]
    holdout_origins = final.holdout["origin"]
    metrics = {
        "case_id": "B",
        "baseline": {"name": BASELINE_NAME, "metrics": _pick(holdout.loc["baseline"])},
        "modell": {"name": MODEL_NAME, "metrics": _pick(holdout.loc["modell"])},
        "testaufteilung": (
            "Rolling Origin mit 14-Tage-Fenstern; Training je Fenster nur mit Daten bis zum Prognosestart. "
            f"Validierung (Modellauswahl, Bandkalibrierung): {validation_origins.nunique()} Fenster, "
            f"Starts {validation_origins.min():%d.%m.%Y}–{validation_origins.max():%d.%m.%Y}. "
            f"Holdout (diese Kennzahlen): {holdout_origins.nunique()} Fenster, "
            f"Starts {holdout_origins.min():%d.%m.%Y}–{holdout_origins.max():%d.%m.%Y}. "
            "Kennzahlen über G01 und G05, kWh pro Tag."
        ),
        "hinweise": (
            "Nur Tage mit gültigem Ist-Wert (fehlende Werte und markierte Ausreißer ausgeschlossen). "
            "Gemessene statt prognostizierte Temperaturen. Wirkung eines Wetterprognosefehlers und die "
            "Unsicherheit des Prognosezeitraums siehe results/evaluation_details.json, ebenso Werte je Gruppe."
        ),
    }
    _write_json("metrics.json", metrics)


def write_details(final: FinalEvaluation, selection: pd.DataFrame, chosen: str,
                  robustness: pd.DataFrame, weather: pd.DataFrame, forecast_frame: pd.DataFrame) -> None:
    """Vollständige Evaluationsergebnisse zur Nachprüfung."""
    details = {
        "modellauswahl": {
            "kriterium": (
                "MAE gesamt (G01+G05) auf den Validierungsfenstern; "
                "innerhalb 1 % gewinnt das einfachere Verfahren"
            ),
            "gewaehlt": chosen,
            "kandidaten": {key: c.name for key, c in CANDIDATES.items()},
            "ergebnisse": selection.to_dict(orient="records"),
        },
        "robustheit_validierung": robustness.to_dict(orient="records"),
        "validierung": final.validation_summary.to_dict(orient="records"),
        "holdout": final.summary.to_dict(orient="records"),
        "band_trefferquote_holdout_gemessenes_wetter": {
            "soll": 0.8,
            "ist": {group: round(float(value), 3) for group, value in final.coverage.items()},
        },
        "wetter_sensitivitaet_holdout": {
            "annahme": (
                f"Temperaturfehler normalverteilt, σ {WEATHER_ERROR_C[0]} °C (Tag 1) bis {WEATHER_ERROR_C[1]} °C "
                "(Tag 14); gleiche Abweichung für Gruppen einer Region"
            ),
            "ergebnis": weather.reset_index(names="gruppe").to_dict(orient="records"),
        },
        "unsicherheit_prognosezeitraum": {
            "verfahren": f"Monte-Carlo, {UNCERTAINTY_RUNS} Läufe: gestörte Wetterprognose + gezogener Backtest-Fehler",
            "je_gruppe": _uncertainty_summary(forecast_frame),
        },
        "vorjahrestest": same_period_last_year(final),
    }
    _write_json("evaluation_details.json", details)


def same_period_last_year(final: FinalEvaluation) -> dict:
    """Erstes Validierungsfenster = gleicher Zeitraum ein Jahr vor der Prognose (gemessenes Wetter)."""
    origin = final.validation["origin"].min()
    window = final.validation[final.validation["origin"] == origin]
    summary = backtest.summarize(window, REQUIRED_GROUPS, ["baseline", "modell"]).set_index(["gruppe", "verfahren"])
    window = window[window["gruppe_id"].isin(REQUIRED_GROUPS)]
    largest = (window["ist_kwh"] - window["modell_kwh"]).abs().groupby(window["gruppe_id"]).max()
    return {
        "trainiert_bis": f"{origin:%Y-%m-%d}",
        "testzeitraum": f"{window['datum'].min():%Y-%m-%d} bis {window['datum'].max():%Y-%m-%d}",
        "je_gruppe": {
            group: {
                "mae_modell_kwh": float(summary.at[(group, "modell"), "mae"]),
                "mape_modell_prozent": float(summary.at[(group, "modell"), "mape_prozent"]),
                "mae_baseline_kwh": float(summary.at[(group, "baseline"), "mae"]),
                "mape_baseline_prozent": float(summary.at[(group, "baseline"), "mape_prozent"]),
                "groesster_fehler_modell_kwh": round(float(largest[group]), 1),
            }
            for group in REQUIRED_GROUPS
        },
    }


def _uncertainty_summary(forecast_frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    width = forecast_frame["obergrenze_kwh"] - forecast_frame["untergrenze_kwh"]
    summary = {}
    for group, part in forecast_frame.assign(bandbreite=width).groupby("gruppe_id"):
        summary[group] = {
            "simulierte_unsicherheit_kwh": round(float(part["simulierte_unsicherheit_kwh"].mean()), 1),
            "bandbreite_tag_1_kwh": round(float(part["bandbreite"].iloc[0]), 1),
            "bandbreite_tag_14_kwh": round(float(part["bandbreite"].iloc[-1]), 1),
        }
    return summary


def _pick(row: pd.Series) -> dict[str, float]:
    return {"mae": float(row["mae"]), "rmse": float(row["rmse"])}


def _write_json(name: str, content: dict) -> None:
    text = json.dumps(content, ensure_ascii=False, indent=2, default=float)
    (RESULTS_DIR / name).write_text(text, encoding="utf-8")
