"""
Place ce fichier dans faceread/backend/tests/conftest.py

Les vrais modules `model` (ViT + YuNet + torch, chargés depuis /app/models)
et `database` (MongoDB) sont remplacés par des faux AVANT l'import de main.py.
Les tests sont ainsi rapides, sans GPU, sans modèle et sans base de données.
"""
import io
import sys
import types
from unittest.mock import MagicMock

import pytest
from PIL import Image

# ---- faux module "model" ----
fake_model = types.ModuleType("model")
fake_model.predict_emotion = MagicMock()
fake_model.check_status = MagicMock()
sys.modules["model"] = fake_model

# ---- faux module "database" ----
fake_db = types.ModuleType("database")
fake_db.collection = MagicMock()
sys.modules["database"] = fake_db


@pytest.fixture(autouse=True)
def reset_mocks():
    """Remet des comportements par défaut avant chaque test."""
    fake_model.predict_emotion.reset_mock(return_value=True, side_effect=True)
    fake_model.check_status.reset_mock(return_value=True, side_effect=True)
    fake_db.collection.reset_mock(return_value=True, side_effect=True)

    fake_model.check_status.return_value = "ViT ready (7 labels)"
    fake_model.predict_emotion.return_value = {
        "faces": [{"face": 1, "emotion": "happiness", "confidence": 0.94}],
        "image": "ZmFrZS1iYXNlNjQ=",
    }
    yield


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from main import app
    return TestClient(app)


@pytest.fixture
def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def model_mock():
    return fake_model


@pytest.fixture
def db_mock():
    return fake_db.collection
