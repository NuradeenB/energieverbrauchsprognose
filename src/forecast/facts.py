"""Fakten-Katalog: jeder Wert, den das LLM nennen darf, mit eindeutiger ID.

Das LLM schreibt keine Zahlen, sondern Platzhalter wie `{G05.mittel_prognose}`.
Python prüft jede ID und setzt danach den fertig formatierten Wert ein. So kann
das LLM weder eine Zahl erfinden noch sie dem falschen Begriff zuordnen.

ID-Schema:
  <fakt>                      allgemein, z. B. `zeitraum`
  <gruppe>.<fakt>             je Gruppe, z. B. `G05.mittel_prognose`
  <gruppe>.<datum>.<fakt>     je Tag, z. B. `G05.2025-11-05.prognose`
"""

import re
from dataclasses import dataclass
from typing import Any

from forecast.config import BAND_QUANTILES, HORIZON_DAYS, NOTABLE_DEVIATION

PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
GLOBAL_FACTS = ("zeitraum", "horizont", "band_niveau", "schwelle_auffaellig")

# Bedeutung je Fakt-Art – steht einmal im Prompt statt bei jedem Fakt
MEANINGS = {
    "zeitraum": "Prognosezeitraum",
    "horizont": "Länge des Prognosezeitraums",
    "band_niveau": "Nennniveau des Bands (10.–90. Perzentil der Simulation); kein garantierter Trefferanteil",
    "schwelle_auffaellig": "Abweichung vom Gruppenmittel, ab der ein Tag auffällig ist",
    "name": "Name der Gruppe mit Energieträger",
    "mittel_prognose": "mittlere Tagesprognose im Zeitraum",
    "mittel_letzte_14_tage": "mittlerer echter Verbrauch der letzten zwei Wochen vor dem Prognosezeitraum",
    "veraenderung_14_tage": "Prognose gegenüber den letzten zwei Wochen (Richtung und Vergleich enthalten)",
    "mittel_vorjahr": "mittlerer Verbrauch im gleichen Zeitraum des Vorjahres",
    "veraenderung_vorjahr": "Prognose gegenüber dem Vorjahr (Richtung und Vergleich enthalten)",
    "temperaturzusammenhang": "wie Temperatur und Prognose zusammen auftreten",
    "fehler_backtest": "mittlerer Fehler im Backtest bei gemessenem Wetter",
    "unsicherheit": "simulierte mittlere Abweichung inklusive Wetterprognosefehler",
    "anzahl_auffaellige_tage": "Zahl der auffälligen Tage mit Definition (Abweichung vom Gruppenmittel, nicht Band)",
    "datum": "Datum des Tages",
    "wochentag": "Wochentag",
    "prognose": "Tagesprognose",
    "band": "Band des Tages (Modell- und Wetterunsicherheit), Niveau siehe band_niveau",
    "temperatur": "prognostizierte Temperatur",
    "abweichung": "Abweichung der Tagesprognose vom Gruppenmittel",
}


@dataclass(frozen=True)
class Fact:
    value: str
    group: str | None = None
    day: str | None = None


def german(value: float, decimals: int = 0) -> str:
    """Zahl im deutschen Format: 2.514 bzw. 78,3."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def signed_percent(percent: float) -> str:
    """Prozent mit Vorzeichen, z. B. '+17,4 %' oder '−32,5 %'."""
    sign = "+" if percent > 0 else "−" if percent < 0 else "±"
    return f"{sign}{german(abs(percent), 1)} %"


def change(value: float, reference: float | None, compared_to: str = "") -> str:
    """Veränderung mit Richtung, z. B. '12,4 % höher als in den letzten 14 Tagen'."""
    if not reference:  # fehlt oder 0 – keine Division durch null
        return f"kein Vergleichswert {compared_to}".strip()
    percent = (value / reference - 1) * 100
    return f"{german(abs(percent), 1)} % {'höher' if percent > 0 else 'niedriger'} {compared_to}".strip()


def build(context: dict[str, Any]) -> dict[str, Fact]:
    days = [d["datum"] for g in context["gruppen"] for d in g["tage"]]
    facts = {
        "zeitraum": Fact(f"{_date(min(days))} bis {_date(max(days))}"),
        "horizont": Fact(f"{HORIZON_DAYS} Tage"),
        "band_niveau": Fact(f"nominal {round((BAND_QUANTILES[1] - BAND_QUANTILES[0]) * 100)} %"),
        "schwelle_auffaellig": Fact(f"{round(NOTABLE_DEVIATION * 100)} %"),
    }
    for g in context["gruppen"]:
        gid, mean = g["gruppe_id"], g["mittel_prognose_kwh"]
        per_group = {
            "name": f"{g['energietraeger']} ({gid})",
            "mittel_prognose": _kwh(g["mittel_prognose_kwh"]),
            "mittel_letzte_14_tage": _kwh(g["mittel_letzte_14_tage_ist_kwh"]),
            "veraenderung_14_tage": change(
                mean, g["mittel_letzte_14_tage_ist_kwh"], f"als in den letzten {HORIZON_DAYS} Tagen"
            ),
            "mittel_vorjahr": _kwh(g["mittel_vorjahr_kwh"]),
            "veraenderung_vorjahr": change(mean, g["mittel_vorjahr_kwh"], "als im gleichen Zeitraum des Vorjahres"),
            "temperaturzusammenhang": g["zusammenhang_temperatur"],
            "fehler_backtest": _kwh(g["backtest_mae_kwh"], 1),
            "unsicherheit": _kwh(g["erwarteter_fehler_mit_wetterunsicherheit_kwh"], 1),
            "anzahl_auffaellige_tage": _notable_count(g["anzahl_auffaellige_tage"]),
        }
        facts.update({f"{gid}.{key}": Fact(value, gid) for key, value in per_group.items()})
        for d in g["tage"]:
            low, high = d["band_80_prozent_kwh"]
            per_day = {
                "datum": _date(d["datum"]),
                "wochentag": d["wochentag"],
                "prognose": _kwh(d["prognose_kwh"]),
                "band": f"{german(low)}–{german(high)} kWh",
                "temperatur": f"{german(d['temperatur_c'], 1)} °C",
                "abweichung": signed_percent(d["abweichung_prozent"]),
            }
            facts.update({
                f"{gid}.{d['datum']}.{key}": Fact(value, gid, d["datum"]) for key, value in per_day.items()
            })
    return facts


def referenced(text: str) -> list[str]:
    return PLACEHOLDER.findall(text)


def strip(text: str) -> str:
    """Text ohne Platzhalter – das, was das LLM selbst formuliert hat."""
    return PLACEHOLDER.sub(" ", text)


SENTENCE_START = re.compile(r"(^|[.!?]\s+)([a-zäöü])")


def render(text: str, facts: dict[str, Fact]) -> str:
    """Platzhalter durch Werte ersetzen; ein Wert am Satzanfang beginnt groß."""
    filled = PLACEHOLDER.sub(lambda m: facts[m.group(1)].value, text)
    return SENTENCE_START.sub(lambda m: m.group(1) + m.group(2).upper(), filled)


def catalog(facts: dict[str, Fact]) -> dict[str, str]:
    """Kompakte Sicht für den Prompt: ID → Wert."""
    return {key: fact.value for key, fact in facts.items()}


def _kwh(value: float | None, decimals: int = 0) -> str:
    return "nicht verfügbar" if value is None else f"{german(value, decimals)} kWh"


def _notable_count(count: int) -> str:
    definition = f"Abweichung von mindestens {round(NOTABLE_DEVIATION * 100)} % vom Gruppenmittel der Prognose"
    if count == 0:
        return f"keine auffälligen Tage ({definition})"
    return f"{count} auffällige{'r' if count == 1 else ''} Tag{'' if count == 1 else 'e'} ({definition})"


def _date(iso: str) -> str:
    year, month, day = iso.split("-")
    return f"{day}.{month}.{year}"
