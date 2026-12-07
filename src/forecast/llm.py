"""LLM-Interpretation der Prognose mit überprüfbarer Ausgabe.

Grundsatz: Das LLM rechnet nicht und schreibt keine Zahlen. Es wählt Fakten aus
einem Katalog (facts.py) und setzt sie als Platzhalter `{ID}` in seinen Text.
Jede Antwort wird automatisch geprüft:
  1. Schema (Pydantic)
  2. Jede Fakt-ID existiert
  3. Keine Ziffern außerhalb von Platzhaltern – Zahlen kommen nur aus Fakten
  4. Fakten passen zum Satz: ein Satz mit Gruppenwerten nennt die Gruppe, ein Satz über Gas nutzt keine
     Strom-Fakten, Tagesfakten eines Satzes gehören zum selben Tag, Fakten stehen nicht neben Begriffen,
     die ihnen eine falsche Bedeutung geben (z. B. auffällige Tage ≠ Tage außerhalb des Bands)
  5. Vollständigkeit: Zusammenfassung behandelt jede Gruppe, Unsicherheit nennt sie für jede Gruppe
  6. Richtungen (höher, steigt …) nur über Fakten, nicht frei formuliert
  7. Keine Kausalbehauptungen
Danach setzt Python die geprüften Werte ein. Die Liste der auffälligen Tage erzeugt
Python selbst – vollständig und ohne LLM. Besteht eine Antwort die Prüfung
nicht, folgt ein zweiter Versuch mit den Prüfmeldungen, danach ein Vorlagentext.
"""

import json
import re
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError

from forecast import facts as fact_catalog
from forecast.config import OLLAMA_MODEL, OLLAMA_TIMEOUT_S, OLLAMA_URL
from forecast.facts import Fact

# Formulierungen, die eine Korrelation als Ursache darstellen (Wortstämme)
CAUSAL_WORDS = (
    "verursach", "bewirk", "beweis", "wegen", "aufgrund", "führt zu", "führen zu", "ursache",
    "weil", "deshalb", "daher", "dadurch", "folglich", "grund", "gründ", "verantwortlich", "sorgt für", "löst aus",
    "zurückzuführen", "infolge", "bedingt", "liegt an",
)
# Richtungsaussagen dürfen nur aus Fakten kommen (z. B. {G05.veraenderung_14_tage})
DIRECTION_WORDS = (
    "steig", "sink", "höher", "niedriger", "anstieg", "rückgang", "zunahme", "abnahme", "zunehm", "abnehm",
)
CAUSAL_PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in CAUSAL_WORDS) + r")\w*", re.IGNORECASE)
DIRECTION_PATTERN = re.compile(r"\b(?:" + "|".join(DIRECTION_WORDS) + r")\w*", re.IGNORECASE)
GROUP_ID = re.compile(r"\bG\d{2}\b")
# Fakt-Art → Wortstämme, die im selben Satz eine falsche Bedeutung erzeugen
MEANING_CONFLICTS = {
    "anzahl_auffaellige_tage": ("band", "außerhalb", "ausreißer"),
    "band_niveau": ("auffällig",),
}
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")

SYSTEM_PROMPT = f"""Du bist Analyst bei einem Energieversorger und erläuterst eine Verbrauchsprognose.
Du bekommst einen Katalog von Fakten (ID → Wert) und eine Liste auffälliger Tage.

Regeln:
- Schreibe KEINE Ziffern im Text, auch nicht "14 Tage" oder "80 %". Jeden Wert, jedes Datum und jede Prozentangabe
  setzt du als Platzhalter {{ID}} ein, genau mit einer ID aus dem Katalog.
- Allgemeine IDs ohne Gruppe: {", ".join("{{" + key + "}}" for key in fact_catalog.GLOBAL_FACTS)}.
- Die Zusammenfassung behandelt JEDE Gruppe im Katalog, je Gruppe ein bis zwei Sätze.
- Jeder Satz mit Werten einer Gruppe nennt diese Gruppe über {{<Gruppe>.name}} und nutzt nur ihre Fakten.
- Nenne in "moegliche_einflussfaktoren" zwei bis drei kurze Stichworte ohne Ziffern, z. B. "Temperatur".
- Richtungen formulierst du nie selbst: Die Wörter höher, niedriger, steigt, sinkt, Anstieg, Rückgang, Zunahme,
  Abnahme dürfen in deinem eigenen Text NICHT vorkommen. Die Fakten veraenderung_14_tage, veraenderung_vorjahr und
  temperaturzusammenhang enthalten Richtung und Vergleich bereits vollständig – setze sie unverändert ein.
  Vergleiche zwei Werte nicht selbst (nicht "X ist größer als Y"); nenne sie nur nebeneinander.
- Beispiel: "Für {{G05.name}} liegt die Prognose im Mittel bei {{G05.mittel_prognose}}, {{G05.veraenderung_14_tage}}.
  Dabei gilt: {{G05.temperaturzusammenhang}}. Der Fehler im Backtest beträgt {{G05.fehler_backtest}}, mit
  Wetterunsicherheit etwa {{G05.unsicherheit}}; das Band je Tag ist auf {{band_niveau}} ausgelegt."
- Das Feld "unsicherheit" nennt für JEDE Gruppe ihren Wert {{<Gruppe>.unsicherheit}}.
- Ein Satz mit Tageswerten bezieht sich auf genau einen Tag; Werte verschiedener Tage stehen in getrennten Sätzen.
- Die auffälligen Tage listet das System selbst. Du kannst ihre Zahl nennen ({{<Gruppe>.anzahl_auffaellige_tage}})
  und einzelne Tage über ihre Tagesfakten erwähnen, z. B. {{G05.2025-11-05.datum}} mit {{G05.2025-11-05.temperatur}}.
- Beschreibe Zusammenhänge vorsichtig ("geht einher mit", "fällt zusammen mit").
  Verwende keine Wörter, die eine Ursache behaupten (Wortstämme): {", ".join(CAUSAL_WORDS)}.
- Mache die Unsicherheit sichtbar: fehler_backtest, unsicherheit und das Band einzelner Tage.
- Schreibe sachlich und knapp auf Deutsch: Zusammenfassung höchstens 6 Sätze, Unsicherheit höchstens 2 Sätze,
  Einflussfaktoren höchstens 3 Stichworte. Keine Vermutungen über Gründe.

Bedeutung der Fakt-Arten (letzter Teil der ID):
""" + "\n".join(f"- {key}: {meaning}" for key, meaning in fact_catalog.MEANINGS.items())


class Interpretation(BaseModel):
    """Was das LLM schreibt: nur Fließtext mit Platzhaltern."""

    zusammenfassung: str = Field(max_length=900)
    moegliche_einflussfaktoren: list[str] = Field(max_length=3)
    unsicherheit: str = Field(max_length=450)


class LLMUnavailable(Exception):
    pass


def interpret(context: dict[str, Any]) -> dict[str, Any]:
    """Geprüfte, mit Werten gefüllte Interpretation; `quelle` ist "llm" oder "vorlage"."""
    facts = fact_catalog.build(context)
    feedback: list[str] = []
    for _ in range(2):
        try:
            raw = _call_ollama(context, facts, feedback)
        except LLMUnavailable as exc:
            return _fallback(context, facts, [f"LLM nicht erreichbar: {exc}"])
        try:
            result = Interpretation.model_validate_json(raw)
        except ValidationError as exc:
            feedback = [f"Ungültiges JSON-Schema: {exc.errors()[0]['msg']}"]
            continue
        feedback = validate(result, context, facts)
        if not feedback:
            return _rendered("llm", OLLAMA_MODEL, result, context, facts, [])
    return _fallback(context, facts, feedback)


def validate(result: Interpretation, context: dict[str, Any], facts: dict[str, Fact] | None = None) -> list[str]:
    """Liste der Verstöße; leer bedeutet bestanden."""
    facts = facts or fact_catalog.build(context)
    texts = [result.zusammenfassung, result.unsicherheit, *result.moegliche_einflussfaktoren]
    issues = []

    unknown = sorted({ref for text in texts for ref in fact_catalog.referenced(text) if ref not in facts})
    if unknown:
        hints = [f"{ref} → {{{ref.rsplit('.', 1)[-1]}}}" for ref in unknown
                 if ref.rsplit(".", 1)[-1] in fact_catalog.GLOBAL_FACTS]
        issues.append(f"Unbekannte Fakt-IDs: {unknown}" + (f" (richtig: {hints})" if hints else ""))

    sentences = [s for text in texts for s in SENTENCE_END.split(text)]
    with_digits = [s for s in sentences if re.search(r"\d", GROUP_ID.sub(" ", fact_catalog.strip(s)))]
    if with_digits:
        issues.append(f"Zahlen ohne Fakt-Platzhalter in: {with_digits}")

    mismatched = [s for text in texts for s in _sentences_with_foreign_values(text, context, facts)]
    if mismatched:
        issues.append(f"Satz nennt nicht die Gruppe seiner Werte oder mischt Gruppen: {mismatched}")

    mixed_days = [s for s in sentences if len(_days_in(s, facts)) > 1]
    if mixed_days:
        issues.append(f"Werte verschiedener Tage in einem Satz: {mixed_days}")

    conflicts = [s for s in sentences if _meaning_conflict(s)]
    if conflicts:
        issues.append(f"Fakt steht neben einem Begriff, der ihm eine falsche Bedeutung gibt: {conflicts}")

    covered = {facts[r].group for r in fact_catalog.referenced(result.unsicherheit) if r.endswith(".unsicherheit")
               and r in facts}
    uncovered = sorted({g["gruppe_id"] for g in context["gruppen"]} - covered)
    if uncovered:
        issues.append(f"Feld unsicherheit ohne {{<Gruppe>.unsicherheit}} für: {uncovered}")

    summarized = {facts[r].group for r in fact_catalog.referenced(result.zusammenfassung) if r in facts}
    missing = sorted({g["gruppe_id"] for g in context["gruppen"]} - summarized)
    if missing:
        issues.append(f"Zusammenfassung ohne Gruppe(n): {missing}")

    with_direction = [s for s in sentences if DIRECTION_PATTERN.search(fact_catalog.strip(s))]
    if with_direction:
        issues.append(f"Richtung frei formuliert statt als Fakt in: {with_direction}")

    with_causal = [s for s in sentences if CAUSAL_PATTERN.search(fact_catalog.strip(s))]
    if with_causal:
        issues.append(f"Kausale Formulierung in: {with_causal}")
    return issues


def _days_in(sentence: str, facts: dict[str, Fact]) -> set[str]:
    return {facts[r].day for r in fact_catalog.referenced(sentence) if r in facts and facts[r].day}


def _meaning_conflict(sentence: str) -> bool:
    words = fact_catalog.strip(sentence).lower()
    kinds = {ref.rsplit(".", 1)[-1] for ref in fact_catalog.referenced(sentence)}
    return any(stem in words for kind in kinds for stem in MEANING_CONFLICTS.get(kind, ()))


def _sentences_with_foreign_values(text: str, context: dict[str, Any], facts: dict[str, Fact]) -> list[str]:
    """Sätze, deren Gruppenwerte nicht zur genannten Gruppe passen.

    Ein Satz ohne Gruppennamen bezieht sich auf die zuletzt genannte Gruppe ("Dabei gilt: …");
    bei nur einer Gruppe ist jede Zuordnung eindeutig.
    """
    groups = {g["gruppe_id"] for g in context["gruppen"]}
    wrong, subject = [], groups if len(groups) == 1 else set()
    for sentence in SENTENCE_END.split(text):
        refs = [(ref, facts[ref]) for ref in fact_catalog.referenced(sentence) if ref in facts]
        named = {fact.group for ref, fact in refs if ref.endswith(".name")}
        words = fact_catalog.strip(sentence)
        for g in context["gruppen"]:
            if g["gruppe_id"] in words or re.search(rf"\b{re.escape(g['energietraeger'])}\b", words):
                named.add(g["gruppe_id"])
        subject = named or subject
        used = {fact.group for _, fact in refs if fact.group is not None}
        if used and not (subject and used <= subject):
            wrong.append(sentence)
    return wrong


def _rendered(source: str, model: str | None, result: Interpretation, context: dict[str, Any],
              facts: dict[str, Fact], issues: list[str]) -> dict[str, Any]:
    """Platzhalter durch geprüfte Werte ersetzen, auffällige Tage ergänzen; genutzte IDs = Datenreferenzen."""
    def fill(text: str) -> str:
        return fact_catalog.render(text, facts)

    days = _notable_days(context)
    texts = [result.zusammenfassung, result.unsicherheit, *result.moegliche_einflussfaktoren,
             *(day["hinweis"] for day in days)]
    filled = {
        "zusammenfassung": fill(result.zusammenfassung),
        "auffaellige_tage": [{**day, "hinweis": fill(day["hinweis"])} for day in days],
        "moegliche_einflussfaktoren": [fill(text) for text in result.moegliche_einflussfaktoren],
        "unsicherheit": fill(result.unsicherheit),
    }
    used = sorted({ref for text in texts for ref in fact_catalog.referenced(text)})
    return {"quelle": source, "modell": model, "interpretation": filled, "fakten": used, "pruefung": issues}


def _notable_days(context: dict[str, Any]) -> list[dict[str, str]]:
    """Alle von Python markierten Tage mit festem Hinweistext aus Tagesfakten."""
    return [
        {"gruppe_id": g["gruppe_id"], "datum": d["datum"],
         "hinweis": f"{{{g['gruppe_id']}.{d['datum']}.prognose}} bei {{{g['gruppe_id']}.{d['datum']}.temperatur}}, "
                    f"{{{g['gruppe_id']}.{d['datum']}.abweichung}} zum Gruppenmittel"}
        for g in context["gruppen"] for d in g["tage"] if d["auffaellig"]
    ]


def _call_ollama(context: dict[str, Any], facts: dict[str, Fact], feedback: list[str]) -> str:
    notable = [f"{g['gruppe_id']} {d['datum']}" for g in context["gruppen"] for d in g["tage"] if d["auffaellig"]]
    data = {"fakten": fact_catalog.catalog(facts), "auffaellige_tage": notable}
    user = "Daten:\n" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if feedback:
        user += "\n\nDeine letzte Antwort verletzte diese Regeln, bitte korrigieren:\n- " + "\n- ".join(feedback)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "format": Interpretation.model_json_schema(),
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 12288, "num_predict": 1500},
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT_S)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.RequestException as exc:
        raise LLMUnavailable(str(exc)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMUnavailable(f"unerwartete Antwort von Ollama: {exc!r}") from exc


def _fallback(context: dict[str, Any], facts: dict[str, Fact], issues: list[str]) -> dict[str, Any]:
    """Vorlagentext aus denselben Fakten, falls das LLM scheitert."""
    return _rendered("vorlage", None, template(context), context, facts, issues)


def template(context: dict[str, Any]) -> Interpretation:
    """Fester Text mit Platzhaltern – besteht dieselben Prüfungen wie eine LLM-Antwort."""
    groups = [g["gruppe_id"] for g in context["gruppen"]]
    return Interpretation(
        zusammenfassung=" ".join(
            f"{{{g}.name}}: im Mittel {{{g}.mittel_prognose}} je Tag, {{{g}.veraenderung_14_tage}} und "
            f"{{{g}.veraenderung_vorjahr}}." for g in groups
        ),
        moegliche_einflussfaktoren=["Temperatur", "Wochenende und Feiertage"],
        unsicherheit=" ".join(
            f"{{{g}.name}}: Fehler bei gemessenem Wetter {{{g}.fehler_backtest}} je Tag, mit Unsicherheit der "
            f"Wetterprognose etwa {{{g}.unsicherheit}}; das Band je Tag ist auf {{band_niveau}} ausgelegt."
            for g in groups
        ),
    )
