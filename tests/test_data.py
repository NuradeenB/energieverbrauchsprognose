"""SQL-Pipeline: Qualitätsprüfung, temperaturbereinigte Ausreißererkennung, Wetter-Join."""

import shutil

import numpy as np
import pandas as pd
import pytest

from forecast import data
from forecast.config import FORECAST_START, HORIZON_DAYS


def _write_inputs(directory, history: pd.DataFrame) -> None:
    history.to_csv(directory / "tagesverbrauch_historie.csv", index=False)
    pd.DataFrame({
        "datum": pd.date_range(FORECAST_START, periods=HORIZON_DAYS).strftime("%Y-%m-%d"), "region": "Sued",
        "temperatur_prognose_c": 4.0, "wochenende": 0, "feiertag_beispiel": 0,
    }).to_csv(directory / "wetterprognose_14_tage.csv", index=False)


@pytest.fixture
def synthetic_history() -> pd.DataFrame:
    """Gasgruppe mit bekanntem Temperatureffekt: 800 kWh + 150 kWh je Heizgradtag."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", "2025-10-31")
    temperature = 10 + 10 * np.sin(2 * np.pi * (days.day_of_year - 100) / 365.25) + rng.normal(0, 2, len(days))
    consumption = 800 + 150 * np.clip(15 - temperature, 0, None) + rng.normal(0, 30, len(days))
    return pd.DataFrame({
        "datum": days.strftime("%Y-%m-%d"), "gruppe_id": "G05", "energietraeger": "Gas", "region": "Sued",
        "temperatur_c": temperature, "wochenende": (days.day_of_week >= 5).astype(int),
        "feiertag_beispiel": 0, "verbrauch_kwh": consumption,
    })


def _flagged(con) -> list[pd.Timestamp]:
    flags = con.sql("SELECT datum FROM verbrauch_geprueft WHERE ausreisser ORDER BY datum").df()["datum"]
    return list(pd.to_datetime(flags))


def test_quality_report_matches_raw_csv():
    raw = pd.read_csv(data.DATA_DIR / "tagesverbrauch_historie.csv", encoding="utf-8-sig")
    report = data.quality_report(data.connect())
    assert report["fehlende_werte"].sum() == raw["verbrauch_kwh"].isna().sum()
    assert report["duplikate"].sum() == 0
    assert report["kalenderluecken"].sum() == 0


def test_planted_outlier_is_flagged_and_removed(tmp_path, synthetic_history):
    outlier_day = pd.Timestamp("2025-03-10")
    row = synthetic_history["datum"] == outlier_day.strftime("%Y-%m-%d")
    synthetic_history.loc[row, "verbrauch_kwh"] *= 0.4  # Messfehler
    _write_inputs(tmp_path, synthetic_history)

    con = data.connect(tmp_path)
    model_input = data.load_model_input(con)
    assert _flagged(con) == [outlier_day]
    assert model_input.loc[model_input["datum"] == outlier_day, "verbrauch_kwh"].isna().all()


def test_extreme_but_genuine_cold_day_is_kept(tmp_path, synthetic_history):
    cold_day = synthetic_history["datum"] == "2025-01-15"
    synthetic_history.loc[cold_day, "temperatur_c"] = -15.0
    synthetic_history.loc[cold_day, "verbrauch_kwh"] = 800 + 150 * 30  # passt zur Temperatur
    _write_inputs(tmp_path, synthetic_history)

    assert pd.Timestamp("2025-01-15") not in _flagged(data.connect(tmp_path))


def test_outlier_flags_do_not_depend_on_later_data(tmp_path):
    """Keine Leckage: Spätere Werte dürfen die Bereinigung früherer Tage nicht verändern."""
    cutoff = pd.Timestamp("2025-06-01")
    shutil.copy(data.DATA_DIR / "wetterprognose_14_tage.csv", tmp_path)
    raw = pd.read_csv(data.DATA_DIR / "tagesverbrauch_historie.csv", encoding="utf-8-sig")
    raw.loc[pd.to_datetime(raw["datum"]) > cutoff, "verbrauch_kwh"] *= 3
    raw.to_csv(tmp_path / "tagesverbrauch_historie.csv", index=False)

    before = [d for d in _flagged(data.connect()) if d <= cutoff]
    after = [d for d in _flagged(data.connect(tmp_path)) if d <= cutoff]
    assert before == after


def test_missing_input_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"tagesverbrauch_historie\.csv"):
        data.connect(tmp_path)


def test_weather_forecast_is_joined_by_region(dataset):
    future = dataset.future
    assert (future.groupby("gruppe_id", observed=True)["datum"].nunique() == HORIZON_DAYS).all()

    weather = pd.read_csv(data.DATA_DIR / "wetterprognose_14_tage.csv", encoding="utf-8-sig", parse_dates=["datum"])
    merged = future.merge(weather, on=["datum", "region"])
    assert len(merged) == len(future)
    assert np.allclose(merged["temperatur_c"], merged["temperatur_prognose_c"])
