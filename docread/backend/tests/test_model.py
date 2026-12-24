import importlib.util
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from PIL import Image


@pytest.fixture(scope="module")
def real_model():
    stubs = {
        "pillow_heif": MagicMock(),
        "pymupdf": pymupdf,
    }
    path = Path(__file__).resolve().parents[1] / "model.py"
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("model_real", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def image_bytes(size=(64, 64), fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format=fmt)
    return buf.getvalue()


def test_check_status(real_model, monkeypatch):
    mock_urlopen = MagicMock()
    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)
    assert real_model.check_status() == "Qwen3-VL ready"


def test_image_content(real_model):
    img = Image.new("RGB", (100, 100), "white")
    content = real_model.image_content(img)
    assert content["type"] == "image_url"
    assert content["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_image_content_resizes(real_model):
    img = Image.new("RGB", (3000, 1500), "white")
    content = real_model.image_content(img)
    assert content["type"] == "image_url"


def test_load_pages_pdf_with_text(real_model, monkeypatch):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Facture numéro 12345 " * 30)
    data = doc.tobytes()
    doc.close()

    pages = real_model.load_pages("facture.pdf", data)
    assert len(pages) == 1
    assert pages[0]["type"] == "text"

def test_load_pages_pdf_with_text(real_model, monkeypatch):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Facture numéro 12345 " * 60)
    data = doc.tobytes()
    doc.close()

    monkeypatch.setattr(
        pymupdf.Page, "get_images", lambda self: []
    )

    pages = real_model.load_pages("facture.pdf", data)
    assert len(pages) == 1
    assert pages[0]["type"] == "text"

def test_load_pages_pdf_without_extension(real_model):
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()

    pages = real_model.load_pages("facture", data)
    assert len(pages) == 1


def test_load_pages_image_png(real_model):
    pages = real_model.load_pages("a.png", image_bytes(fmt="PNG"))
    assert len(pages) == 1
    assert pages[0]["type"] == "image_url"


def test_load_pages_image_jpg(real_model):
    pages = real_model.load_pages("a.jpg", image_bytes(fmt="JPEG"))
    assert len(pages) == 1
    assert pages[0]["type"] == "image_url"


def test_load_pages_unknown_extension_falls_back_to_image(real_model):
    pages = real_model.load_pages("scan.dat", image_bytes())
    assert len(pages) == 1
    assert pages[0]["type"] == "image_url"


def test_load_pages_unsupported_content_raises(real_model):
    with pytest.raises(ValueError, match="Format non supporté"):
        real_model.load_pages("note.txt", b"not an image")


def test_ask_model(real_model, monkeypatch):
    mock_response = MagicMock()
    mock_response.__enter__.return_value = io.BytesIO(
        b'{"choices": [{"message": {"content": "{\\"fournisseur\\": \\"Acme\\"}"}}]}'
    )
    mock_urlopen = MagicMock(return_value=mock_response)
    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    result = real_model.ask_model({"type": "text", "text": "facture"})
    assert "fournisseur" in result


def test_predict_invoice_success(real_model, monkeypatch):
    monkeypatch.setattr(
        real_model,
        "load_pages",
        lambda filename, file_bytes: [{"type": "text", "text": "facture"}],
    )
    monkeypatch.setattr(
        real_model,
        "ask_model",
        MagicMock(return_value='{"fournisseur": "Acme SAS", "total_ttc": "120,00 €"}'),
    )
    result = real_model.predict_invoice("facture.pdf", b"data")
    assert result["pages_count"] == 1
    page = result["pages"][0]
    assert page["page"] == 1
    assert page["error"] is None
    assert page["data"]["fournisseur"] == "Acme SAS"
    assert page["data"]["total_ttc"] == "120,00 €"
    assert page["data"]["date_facture"] is None
    assert set(page["data"]) == {"date_facture", "fournisseur", "client", "total_ttc", "tva"}


def test_predict_invoice_invalid_json_sets_page_error(real_model, monkeypatch):
    monkeypatch.setattr(
        real_model,
        "load_pages",
        lambda filename, file_bytes: [{"type": "text", "text": "facture"}],
    )
    monkeypatch.setattr(real_model, "ask_model", MagicMock(return_value="pas de json"))
    result = real_model.predict_invoice("facture.pdf", b"data")
    page = result["pages"][0]
    assert page["error"]
    assert all(value is None for value in page["data"].values())


def test_predict_invoice_one_bad_page_does_not_stop_the_others(real_model, monkeypatch):
    monkeypatch.setattr(
        real_model,
        "load_pages",
        lambda filename, file_bytes: [
            {"type": "text", "text": "page1"},
            {"type": "text", "text": "page2"},
        ],
    )
    monkeypatch.setattr(
        real_model,
        "ask_model",
        MagicMock(side_effect=[
            '{"fournisseur": "Acme SAS"}',
            "pas de json",
        ]),
    )
    result = real_model.predict_invoice("facture.pdf", b"data")
    assert result["pages_count"] == 2
    assert result["pages"][0]["error"] is None
    assert result["pages"][1]["error"]