import json

import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from src import config


@pytest.fixture(scope="session")
def sample_request() -> dict:
    return json.loads((config.DATA_DIR / "sample_request.json").read_text())


@pytest.fixture()
def client():
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="session")
def small_dataset():
    """A tiny, self-contained synthetic dataset (no committed data needed)."""
    from src.data_pipeline import add_point_in_time_features
    from src.generate_data import DEFAULT_PARAMS, generate
    params = {**DEFAULT_PARAMS, "n_customers": 400}
    return add_point_in_time_features(generate(params, seed=7))
