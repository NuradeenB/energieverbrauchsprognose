"""Pflicht-Ergebnisdateien gemäß 03_Abgabe_und_Ergebnisformate, erzeugt über die CLI."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from forecast import cli, llm, llm_tests, pipeline
from forecast.config import FORECAST_START, HORIZON_DAYS, REQUIRED_GROUPS


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    """Führt `python -m forecast prognose` in ein temporäres Verzeichnis aus."""
    target = tmp_path_factory.mktemp("results")
    with pytest.MonkeyPatch.context() as patch:
        for module in (cli, pipeline, llm_tests):
            patch.setattr(module, "RESULTS_DIR", target)
        patch.setattr(cli, "DOCS_DIR", target)
        outcome = CliRunner().invoke(cli.app, ["prognose"])
    assert outcome.exit_code == 0, outcome.output
    return target


def test_cli_reports_expected_errors_without_traceback(monkeypatch):
    def broken():
        raise FileNotFoundError("Eingabedateien fehlen in /tmp/x")

    monkeypatch.setattr(pipeline, "load_dataset", broken)
    outcome = CliRunner().invoke(cli.app, ["evaluieren"])
    assert outcome.exit_code == 1
    assert "Fehler: Eingabedateien fehlen" in outcome.output
    assert "Traceback" not in outcome.output


def test_ergebnisse_csv_format(results_dir):
    frame = pd.read_csv(results_dir / "ergebnisse.csv")
    assert list(frame.columns) == ["gruppe_id", "datum", "prognose_kwh", "modell"]
    assert len(frame) == len(REQUIRED_GROUPS) * HORIZON_DAYS == 28
    assert set(frame["gruppe_id"]) == set(REQUIRED_GROUPS)
    assert not frame.duplicated(["gruppe_id", "datum"]).any()
    expected = pd.date_range(FORECAST_START, periods=HORIZON_DAYS).strftime("%Y-%m-%d")
    assert set(frame["datum"]) == set(expected)


def test_metrics_json_matches_template(results_dir):
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"case_id", "baseline", "modell", "testaufteilung", "hinweise"}
    assert metrics["case_id"] == "B"
    for method in ("baseline", "modell"):
        values = metrics[method]["metrics"]
        assert set(values) == {"mae", "rmse"}
        assert all(isinstance(v, float) and v >= 0 for v in values.values())
    assert metrics["modell"]["metrics"]["mae"] < metrics["baseline"]["metrics"]["mae"]


def test_evaluation_details_are_written(results_dir):
    details = json.loads((results_dir / "evaluation_details.json").read_text(encoding="utf-8"))
    assert details["modellauswahl"]["gewaehlt"] in details["modellauswahl"]["kandidaten"]
    assert set(details["band_trefferquote_holdout_gemessenes_wetter"]["ist"]) >= set(REQUIRED_GROUPS)
    assert set(details["unsicherheit_prognosezeitraum"]["je_gruppe"]) == set(REQUIRED_GROUPS)
    vorjahr = details["vorjahrestest"]
    assert vorjahr["testzeitraum"] == "2024-11-01 bis 2024-11-14"
    for group in REQUIRED_GROUPS:
        assert vorjahr["je_gruppe"][group]["mae_modell_kwh"] < vorjahr["je_gruppe"][group]["mae_baseline_kwh"]


def test_llm_tests_jsonl_format(dataset, model_error, tmp_path, monkeypatch):
    def offline(*_):
        raise llm.LLMUnavailable("Test ohne Ollama")

    monkeypatch.setattr(llm, "_call_ollama", offline)
    monkeypatch.setattr(llm_tests, "RESULTS_DIR", tmp_path)
    llm_tests.run(dataset, model_error)

    lines = (tmp_path / "llm_tests.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert len(records) >= 3
    assert {r["typ"] for r in records} == {"normal", "fehlende_daten", "ungueltige_eingabe"}
    assert len({r["test_id"] for r in records}) == len(records)
    for record in records:
        assert set(record) == {"test_id", "typ", "eingabe", "antwort", "datenreferenzen", "pruefergebnis"}
        assert record["pruefergebnis"] in {"bestanden", "nicht_bestanden", "nicht_geprueft"}
        assert isinstance(record["datenreferenzen"], list)
