"""Kommandozeile: python -m forecast <befehl>"""

import functools
import json
from collections.abc import Callable
from dataclasses import dataclass

import duckdb
import pandas as pd
import typer

from forecast import assistant, data, evaluation, llm_tests, pipeline
from forecast.config import DOCS_DIR, REQUIRED_GROUPS, RESULTS_DIR
from forecast.plots import plot_forecast
from forecast.validation import ForecastError

app = typer.Typer(add_completion=False, help="Prognose des Energieverbrauchs – 14-Tage-Prognose mit LLM-Interpretation")


def command(name: str | None = None) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Registriert einen Befehl; erwartbare Fehler werden als kurze Meldung mit Exit-Code 1 ausgegeben."""

    def register(func: Callable[..., None]) -> Callable[..., None]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> None:
            try:
                func(*args, **kwargs)
            except (ForecastError, FileNotFoundError, duckdb.Error) as exc:
                typer.echo(f"Fehler: {exc}", err=True)
                raise typer.Exit(code=1) from exc

        return app.command(name)(wrapper)

    return register


@dataclass
class Prepared:
    dataset: pipeline.Dataset
    final: evaluation.FinalEvaluation


def _prepare() -> Prepared:
    dataset = pipeline.load_dataset()
    return Prepared(dataset=dataset, final=evaluation.final_evaluation(dataset.history))


def _print_table(title: str, table: pd.DataFrame | pd.Series) -> None:
    typer.echo(f"\n{title}")
    typer.echo(table.to_string())


def _select(history: pd.DataFrame) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    """Modellauswahl und Robustheit (nur Validierung), mit Ausgabe."""
    selection, chosen = evaluation.select_model(history)
    robust = evaluation.robustness(history)
    _print_table("Modellauswahl, Validierung (MAE kWh/Tag):",
                 selection.pivot(index="verfahren", columns="gruppe", values="mae"))
    typer.echo(f"Gewählt: {chosen} – {evaluation.CANDIDATES[chosen].name}")
    if chosen != evaluation.PRODUCTION:
        typer.echo(f"WARNUNG: Produktionsmodell ist '{evaluation.PRODUCTION}'", err=True)
    _print_table("Robustheit, Validierung (MAE kWh/Tag):",
                 robust.pivot(index="verfahren", columns="gruppe", values="mae"))
    return selection, chosen, robust


def _write_forecast(prep: Prepared, selection: pd.DataFrame, chosen: str, robust: pd.DataFrame) -> None:
    weather = evaluation.weather_sensitivity(prep.dataset.history, prep.final.validation)
    forecast = pipeline.forecast(prep.dataset, list(REQUIRED_GROUPS), prep.final.model_error)
    pipeline.write_results(forecast, prep.final)
    pipeline.write_details(prep.final, selection, chosen, robust, weather, forecast)
    DOCS_DIR.mkdir(exist_ok=True)
    plot_forecast(prep.dataset.history, forecast, DOCS_DIR / "prognose.png")
    _print_table("Holdout (kWh/Tag):", prep.final.summary.set_index(["gruppe", "verfahren"]))
    typer.echo(f"\n{len(forecast)} Prognosezeilen geschrieben nach {RESULTS_DIR}")


def _write_llm_tests(prep: Prepared) -> None:
    typer.echo("\nLLM-Prüffälle:")
    for record in llm_tests.run(prep.dataset, prep.final.model_error):
        typer.echo(f"{record['test_id']} {record['typ']:<20} {record['pruefergebnis']}")


@command()
def qualitaet() -> None:
    """Datenqualitätsbericht aus der SQL-Pipeline."""
    typer.echo(data.quality_report(data.connect()).to_string(index=False))


@command()
def modellauswahl() -> None:
    """Vergleicht alle Kandidaten auf den Validierungsfenstern und prüft die Robustheit."""
    _select(pipeline.load_dataset().history)


@command()
def evaluieren() -> None:
    """Finale Bewertung auf dem Holdout, Band-Trefferquote, Wetter-Sensitivität."""
    prep = _prepare()
    _print_table("Holdout (kWh/Tag):", prep.final.summary.set_index(["gruppe", "verfahren"]))
    _print_table("Trefferquote 80-%-Band im Holdout (gemessenes Wetter):", prep.final.coverage.round(3))
    weather = evaluation.weather_sensitivity(prep.dataset.history, prep.final.validation)
    _print_table("Holdout mit simulierter Wetterprognose (MAE kWh/Tag, Trefferquote Band):", weather)


@command()
def prognose() -> None:
    """Modellauswahl, Bewertung, Prognose; schreibt results/ und docs/prognose.png."""
    prep = _prepare()
    _write_forecast(prep, *_select(prep.dataset.history))


@command()
def frage(text: str) -> None:
    """Beantwortet eine Anfrage, z. B. "Prognose für G01 und G05, welche Tage sind auffällig?"."""
    prep = _prepare()
    result = assistant.answer(text, prep.dataset, prep.final.model_error)
    result.pop("kontext", None)
    result.pop("datenreferenzen", None)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@command("llm-tests")
def run_llm_tests() -> None:
    """Führt die LLM-Prüffälle aus und schreibt results/llm_tests.jsonl."""
    _write_llm_tests(_prepare())


@command()
def alles() -> None:
    """Gesamter Ablauf: Qualität → Modellauswahl → Bewertung → Prognose → LLM-Prüffälle (jeweils einmal)."""
    qualitaet()
    prep = _prepare()
    _write_forecast(prep, *_select(prep.dataset.history))
    _write_llm_tests(prep)
