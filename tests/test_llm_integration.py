"""Integrationstest mit echtem lokalem LLM. Ausführen mit: pytest -m integration"""

import pytest
import requests

from forecast import assistant
from forecast.config import OLLAMA_URL


def _ollama_available() -> bool:
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _ollama_available(), reason="Ollama nicht erreichbar")
def test_real_llm_answer_passes_all_checks(dataset, model_error):
    result = assistant.answer(
        "Erstelle die Verbrauchsprognose für G01 und G05. Welche Tage weichen auffällig ab?",
        dataset, model_error,
    )
    assert result["status"] == "ok"
    assert result["quelle"] == "llm", result["pruefung"]
    assert result["pruefung"] == []
