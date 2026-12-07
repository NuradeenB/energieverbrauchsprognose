"""Datenzugriff: führt die SQL-Pipeline in DuckDB aus."""

from pathlib import Path

import duckdb
import pandas as pd

from forecast.config import DATA_DIR, FIRST_ORIGIN, HEATING_BASE_C, OUTLIER_THRESHOLD_MAD, SQL_DIR

SQL_STEPS = ("01_staging.sql", "02_qualitaet.sql", "03_modell_input.sql")
INPUT_FILES = ("tagesverbrauch_historie.csv", "wetterprognose_14_tage.csv")


def connect(data_dir: Path = DATA_DIR) -> duckdb.DuckDBPyConnection:
    """Lädt die CSV-Dateien und baut alle Tabellen auf."""
    missing = [name for name in INPUT_FILES if not (Path(data_dir) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Eingabedateien fehlen in {data_dir}: {', '.join(missing)}")

    con = duckdb.connect()
    variables = {
        "data_dir": str(data_dir),
        "heizgrenze_c": HEATING_BASE_C,
        "kalibrierung_bis": pd.Timestamp(FIRST_ORIGIN).date(),
        "ausreisser_schwelle": OUTLIER_THRESHOLD_MAD,
    }
    for name, value in variables.items():
        con.execute(f"SET VARIABLE {name} = ?", [value])
    for step in SQL_STEPS:
        con.execute((SQL_DIR / step).read_text(encoding="utf-8"))
    return con


def load_model_input(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.sql("SELECT * FROM modell_input").df()
    df["datum"] = pd.to_datetime(df["datum"])
    return df


def quality_report(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.sql("SELECT * FROM qualitaetsbericht").df()
