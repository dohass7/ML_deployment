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
        "torch": MagicMock(),
        "transformers": MagicMock(),
        "qwen_vl_utils": MagicMock(),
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


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Voici le résultat : {"a": 1} merci',
    ],
)
def test_extract_json_parses_noisy_responses(real_model, text):
    assert real_model.extract_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["pas de json", "{invalid", '{"a": }'])
def test_extract_json_raises_on_invalid_input(real_model, text):
    with pytest.raises(ValueError):
        real_model.extract_json(text)


@pytest.mark.parametrize("name,fmt", [("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.jpeg", "JPEG")])
def test_load_images_returns_one_rgb_image(real_model, name, fmt):
    images = real_model.load_cv_as_images(name, image_bytes(fmt=fmt))
    assert len(images) == 1
    assert images[0].mode == "RGB"


def test_load_images_resizes_wide_images(real_model):
    images = real_model.load_cv_as_images("big.png", image_bytes(size=(3000, 1500)))
    assert images[0].width == 1024
    assert images[0].height == 512


def test_load_images_keeps_small_images(real_model):
    images = real_model.load_cv_as_images("small.png", image_bytes(size=(200, 100)))
    assert images[0].size == (200, 100)


def test_load_pdf_returns_one_image_per_page(real_model):
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    data = doc.tobytes()
    doc.close()

    images = real_model.load_cv_as_images("facture.pdf", data)
    assert len(images) == 2
    assert all(img.mode == "RGB" and img.width <= 1024 for img in images)

def test_load_pdf_without_extension(real_model):
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    assert len(real_model.load_cv_as_images("facture", data)) == 1

def test_load_unknown_extension_falls_back_to_image(real_model):
    images = real_model.load_cv_as_images("scan.dat", image_bytes())
    assert len(images) == 1


def test_load_unsupported_content_raises(real_model):
    with pytest.raises(ValueError, match="Format non supporté"):
        real_model.load_cv_as_images("note.txt", b"not an image")


class FakeInputs(dict):
    input_ids = [[1, 2, 3]]


@pytest.fixture
def stubbed(real_model, monkeypatch):
    processor = MagicMock()
    processor.apply_chat_template.return_value = "prompt"
    processor.return_value = FakeInputs()
    processor.batch_decode.return_value = [
        '{"fournisseur": "Acme SAS", "total_ttc": "120,00 €"}'
    ]

    llm = MagicMock()
    llm.generate.return_value = [[1, 2, 3, 4, 5]]

    monkeypatch.setattr(real_model, "processor", processor)
    monkeypatch.setattr(real_model, "llm", llm)
    monkeypatch.setattr(
        real_model, "process_vision_info", MagicMock(return_value=(["img"], None))
    )
    monkeypatch.setattr(
        real_model, "load_cv_as_images", lambda name, data: [Image.new("RGB", (10, 10))]
    )
    return processor


def test_predict_invoice_success(real_model, stubbed):
    result = real_model.predict_invoice("facture.pdf", b"data")
    assert result["pages_count"] == 1
    page = result["pages"][0]
    assert page["page"] == 1
    assert page["error"] is None
    assert page["data"]["fournisseur"] == "Acme SAS"
    assert page["data"]["total_ttc"] == "120,00 €"
    assert page["data"]["date_facture"] is None
    assert set(page["data"]) == {"date_facture", "fournisseur", "client", "total_ttc", "tva"}


def test_predict_invoice_invalid_json_sets_page_error(real_model, stubbed):
    stubbed.batch_decode.return_value = ["pas de json"]
    result = real_model.predict_invoice("facture.pdf", b"data")
    page = result["pages"][0]
    assert page["error"]
    assert all(value is None for value in page["data"].values())


def test_predict_invoice_one_bad_page_does_not_stop_the_others(real_model, stubbed, monkeypatch):
    monkeypatch.setattr(
        real_model,
        "load_cv_as_images",
        lambda name, data: [Image.new("RGB", (10, 10)), Image.new("RGB", (10, 10))],
    )
    stubbed.batch_decode.side_effect = [
        ['{"fournisseur": "Acme SAS"}'],
        ["pas de json"],
    ]
    result = real_model.predict_invoice("facture.pdf", b"data")
    assert result["pages_count"] == 2
    assert result["pages"][0]["error"] is None
    assert result["pages"][1]["error"]
