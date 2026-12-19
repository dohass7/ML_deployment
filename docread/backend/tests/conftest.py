import io
import sys
import types
from unittest.mock import MagicMock

import pytest
from PIL import Image

fake_model = types.ModuleType("model")
fake_model.predict_invoice = MagicMock()
fake_model.check_status = MagicMock()
sys.modules["model"] = fake_model

fake_db = types.ModuleType("database")
fake_db.collection = MagicMock()
sys.modules["database"] = fake_db


def sample_result(pages=1):
    return {
        "pages_count": pages,
        "pages": [
            {
                "page": i,
                "data": {
                    "date_facture": "12/03/2025",
                    "fournisseur": "Acme SAS",
                    "client": "Dupont",
                    "total_ttc": "120,00 €",
                    "tva": "20,00 €",
                },
                "raw_response": "{}",
                "error": None,
            }
            for i in range(1, pages + 1)
        ],
    }


@pytest.fixture(autouse=True)
def reset_mocks():
    fake_model.predict_invoice.reset_mock(return_value=True, side_effect=True)
    fake_model.check_status.reset_mock(return_value=True, side_effect=True)
    fake_db.collection.reset_mock(return_value=True, side_effect=True)

    fake_model.check_status.return_value = "Qwen3-VL ready"
    fake_model.predict_invoice.return_value = sample_result()
    yield


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app import app
    return TestClient(app)


@pytest.fixture
def pdf_bytes():
    return b"%PDF-1.4 test"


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
