"""LLM-Interpretation der Prognose mit überprüfbarer Ausgabe.

Grundsatz: Das LLM rechnet nicht. Es erhält ausschließlich berechnete Werte als
JSON und muss strukturiert antworten. Jede Antwort wird automatisch geprüft:
  1. Schema (Pydantic)
  2. Jede genannte Zahl stimmt (gerundet) mit einem übergebenen Wert überein
  3. Nur von Python markierte Tage dürfen als auffällig genannt werden
  4. Keine Kausalbehauptungen
Besteht eine Antwort die Prüfung nicht, folgt ein zweiter Versuch mit den
Prüfmeldungen, danach ein deterministischer Vorlagentext.
"""

import json
import re
from typing import Any

import requests
from pydantic import BaseModel, ValidationError

from forecast.config import OLLAMA_MODEL, OLLAMA_TIMEOUT_S, OLLAMA_URL

# Formulierungen, die eine Korrelation als Ursache darstellen (Wortstämme)
CAUSAL_WORDS = (
    "verursach", "bewirk", "beweis", "wegen", "aufgrund", "führt zu", "führen zu", "ursache",
    "weil", "deshalb", "daher", "dadurch", "folglich", "grund", "gründ", "verantwortlich", "sorgt für", "löst aus",
)
CAUSAL_PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in CAUSAL_WORDS) + r")\w*", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?")
GERMAN_THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?")
MONTHS = "Jan|Feb|Mär|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Nov|Dez"
# Datumsangaben werden vor der Zahlenprüfung entfernt: 2025-11-05, 05.11.(2025), "5. November", "01.–14."
DATE_TEXT = re.compile(
    rf"\d{{4}}-\d{{2}}-\d{{2}}|\b\d{{1,2}}\.\d{{1,2}}\.(?:\d{{4}})?|\b\d{{1,2}}\.(?=\s*(?:[–-]|bis\b|und\b|{MONTHS}))"
)

SYSTEM_PROMPT = f"""Du bist Analyst bei einem Energieversorger und erläuterst eine Verbrauchsprognose.
Regeln:
- Verwende ausschließlich Zahlen aus den übergebenen JSON-Daten. Berechne keine neuen Zahlen.
- Übernimm Aussagen über Richtung (höher/niedriger, Temperaturzusammenhang) nur aus den Feldern
  "veraenderung_zu_letzten_14_tagen", "veraenderung_zum_vorjahr" und "zusammenhang_temperatur".
- Nenne als auffällige Tage nur Tage mit "auffaellig": true.
- Beschreibe Zusammenhänge vorsichtig ("geht einher mit", "fällt zusammen mit", "vermutlich").
  Verwende keine Wörter, die eine Ursache behaupten (Wortstämme): {", ".join(CAUSAL_WORDS)}.
- Mache die Unsicherheit sichtbar: das 80-%-Band je Tag (enthält Modell- und Wetterunsicherheit, wird mit dem
  Prognosetag breiter), den Backtest-Fehler bei gemessenem Wetter und den erwarteten Fehler mit Wetterunsicherheit.
- Nenne keine JSON-Feldnamen, sondern beschreibe Werte in normaler Sprache.
- Schreibe sachlich und knapp auf Deutsch: Zusammenfassung höchstens 5 Sätze, Hinweise je Tag ein Satz."""


class NotableDay(BaseModel):
    gruppe_id: str
    datum: str
    hinweis: str


class Interpretation(BaseModel):
    zusammenfassung: str
    auffaellige_tage: list[NotableDay]
    moegliche_einflussfaktoren: list[str]
    unsicherheit: str


class LLMUnavailable(Exception):
    pass


def interpret(context: dict[str, Any]) -> dict[str, Any]:
    """Gibt eine geprüfte Interpretation zurück; `quelle` ist "llm" oder "vorlage"."""
    feedback: list[str] = []
    for _ in range(2):
        try:
            raw = _call_ollama(context, feedback)
        except LLMUnavailable as exc:
            return _fallback(context, [f"LLM nicht erreichbar: {exc}"])
        try:
            result = Interpretation.model_validate_json(raw)
        except ValidationError as exc:
            feedback = [f"Ungültiges JSON-Schema: {exc.errors()[0]['msg']}"]
            continue
        feedback = validate(result, context)
        if not feedback:
            return {"quelle": "llm", "modell": OLLAMA_MODEL, "interpretation": result.model_dump(), "pruefung": []}
    return _fallback(context, feedback)


def validate(result: Interpretation, context: dict[str, Any]) -> list[str]:
    """Liste der Verstöße; leer bedeutet bestanden."""
    issues = []
    text = " ".join(
        [result.zusammenfassung, result.unsicherheit, *result.moegliche_einflussfaktoren,
         *(day.hinweis for day in result.auffaellige_tage)]
    )

    allowed = _numbers_in(context)
    invented = [n for n in _numbers_in_text(DATE_TEXT.sub(" ", text)) if not _is_known(n, allowed)]
    if invented:
        issues.append(f"Zahlen nicht in den Eingabedaten: {invented}")

    flagged = {(g["gruppe_id"], d["datum"]) for g in context["gruppen"] for d in g["tage"] if d["auffaellig"]}
    unflagged = [f"{d.gruppe_id} {d.datum}" for d in result.auffaellige_tage if (d.gruppe_id, d.datum) not in flagged]
    if unflagged:
        issues.append(f"Nicht markierte Tage als auffällig genannt: {unflagged}")

    causal = sorted({m.group(0).lower() for m in CAUSAL_PATTERN.finditer(text)})
    if causal:
        issues.append(f"Kausale Formulierungen: {causal}")
    return issues


def _call_ollama(context: dict[str, Any], feedback: list[str]) -> str:
    user = "Prognosedaten:\n" + json.dumps(context, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if feedback:
        user += "\n\nDeine letzte Antwort verletzte diese Regeln, bitte korrigieren:\n- " + "\n- ".join(feedback)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "format": Interpretation.model_json_schema(),
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 1500},
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT_S)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.RequestException as exc:
        raise LLMUnavailable(str(exc)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMUnavailable(f"unerwartete Antwort von Ollama: {exc!r}") from exc


def _fallback(context: dict[str, Any], issues: list[str]) -> dict[str, Any]:
    """Deterministischer Text aus denselben Daten, falls das LLM scheitert."""
    summaries, notable = [], []
    for g in context["gruppen"]:
        summaries.append(
            f"{g['gruppe_id']} ({g['energietraeger']}): im Mittel {g['mittel_prognose_kwh']} kWh/Tag, "
            f"gegenüber den letzten 14 Tagen {g['veraenderung_zu_letzten_14_tagen']}, "
            f"gegenüber dem Vorjahr {g['veraenderung_zum_vorjahr']}."
        )
        notable += [
            {"gruppe_id": g["gruppe_id"], "datum": d["datum"],
             "hinweis": f"{d['abweichung_prozent']} % gegenüber dem Mittel, {d['temperatur_c']} °C"}
            for d in g["tage"] if d["auffaellig"]
        ]
    interpretation = Interpretation(
        zusammenfassung=" ".join(summaries),
        auffaellige_tage=notable,
        moegliche_einflussfaktoren=["Temperatur", "Wochenende/Feiertag"],
        unsicherheit=" ".join(
            f"{g['gruppe_id']}: mittlerer Fehler bei gemessenem Wetter {g['backtest_mae_kwh']} kWh/Tag, "
            f"mit Unsicherheit der Wetterprognose "
            f"etwa {g['erwarteter_fehler_mit_wetterunsicherheit_kwh']} kWh/Tag; 80-%-Band je Tag."
            for g in context["gruppen"]
        ),
    )
    return {"quelle": "vorlage", "modell": None, "interpretation": interpretation.model_dump(), "pruefung": issues}


def _numbers_in(value: Any) -> set[float]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {abs(float(value))}
    if isinstance(value, str):
        return set(_numbers_in_text(value))
    if isinstance(value, dict):
        return set().union(*(_numbers_in(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_numbers_in(v) for v in value)) if value else set()
    return set()


def _numbers_in_text(text: str) -> list[float]:
    numbers = []
    for token in NUMBER_PATTERN.findall(text):
        if GERMAN_THOUSANDS.fullmatch(token):
            token = token.replace(".", "")
        numbers.append(float(token.replace(",", ".")))
    return numbers


def _is_known(number: float, allowed: set[float]) -> bool:
    """Bekannt, wenn die Zahl einem übergebenen Wert auf 0 oder 1 Nachkommastelle gerundet entspricht."""
    return any(number in (round(value), round(value, 1)) for value in allowed)
