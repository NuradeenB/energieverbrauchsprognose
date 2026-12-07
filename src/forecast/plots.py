"""Grafik: letzte 8 Wochen Ist-Verbrauch und 14-Tage-Prognose mit 80-%-Band."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

HISTORY_DAYS = 56
ACTUAL_COLOR = "#5b6770"
FORECAST_COLOR = "#1f6fb2"
FORECAST_AREA = "#f2f6fb"
THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))


def plot_forecast(history: pd.DataFrame, forecast: pd.DataFrame, path: Path) -> None:
    groups = sorted(forecast["gruppe_id"].unique())
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 3.4 * len(groups)), sharex=True, squeeze=False)
    start = forecast["datum"].min() - pd.Timedelta(days=HISTORY_DAYS)
    first, last = forecast["datum"].min(), forecast["datum"].max()

    for ax, group in zip(axes[:, 0], groups, strict=True):
        past = history[(history["gruppe_id"] == group) & (history["datum"] >= start)].dropna(subset=["verbrauch_kwh"])
        future = forecast[forecast["gruppe_id"] == group]

        ax.axvspan(first - pd.Timedelta(hours=12), last + pd.Timedelta(hours=12), color=FORECAST_AREA, zorder=0)
        ax.plot(past["datum"], past["verbrauch_kwh"], color=ACTUAL_COLOR, lw=1.3, label="Ist-Verbrauch")
        ax.fill_between(future["datum"], future["untergrenze_kwh"], future["obergrenze_kwh"],
                        color=FORECAST_COLOR, alpha=0.18, lw=0, label="80-%-Band")
        ax.plot(future["datum"], future["prognose_kwh"], color=FORECAST_COLOR, lw=2, marker="o", ms=3.5,
                label="Prognose")

        ax.set_title(f"{group} · {future['energietraeger'].iloc[0]}", loc="left", fontsize=11, weight="bold")
        ax.text(first, 1.02, " Prognose 01.–14.11.", transform=ax.get_xaxis_transform(),
                color=FORECAST_COLOR, fontsize=9, va="bottom")
        ax.set_ylabel("kWh pro Tag")
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    bottom = axes[-1, 0]
    bottom.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
    bottom.set_xlim(start - pd.Timedelta(days=1), last + pd.Timedelta(days=1))

    axes[0, 0].legend(loc="upper left", ncols=3, frameon=False)
    fig.suptitle("Tagesverbrauch: letzte 8 Wochen und 14-Tage-Prognose", x=0.02, ha="left", fontsize=12.5,
                 weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)
