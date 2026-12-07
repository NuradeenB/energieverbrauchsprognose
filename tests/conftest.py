"""Gemeinsame Fixtures. Teure Schritte laufen einmal pro Testlauf (scope="session")."""

import pytest

from forecast import evaluation, pipeline
from forecast.uncertainty import ModelError


@pytest.fixture(scope="session")
def dataset() -> pipeline.Dataset:
    return pipeline.load_dataset()


@pytest.fixture(scope="session")
def final(dataset) -> evaluation.FinalEvaluation:
    return evaluation.final_evaluation(dataset.history)


@pytest.fixture(scope="session")
def model_error(final) -> ModelError:
    return final.model_error
