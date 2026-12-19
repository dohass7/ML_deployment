import pytest

from conftest import sample_result


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["mongodb"] == "connected"
    assert "ready" in body["model_status"]


def test_health_reports_mongo_down(client, db_mock):
    db_mock.count_documents.side_effect = Exception("connection refused")
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["mongodb"].startswith("unreachable")


def test_health_reports_model_down(client, model_mock):
    model_mock.check_status.side_effect = Exception("model missing")
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_status"].startswith("unreachable")


@pytest.mark.parametrize(
    "name,content_type",
    [
        ("note.txt", "text/plain"),
        ("archive.zip", "application/zip"),
        ("data.json", "application/json"),
    ],
)
def test_predict_rejects_unsupported_types(client, name, content_type):
    r = client.post("/predict", files={"file": (name, b"content", content_type)})
    assert r.status_code == 400
    assert "detail" in r.json()


@pytest.mark.parametrize(
    "name,content_type",
    [
        ("facture.pdf", "application/pdf"),
        ("ticket.png", "image/png"),
        ("ticket.jpg", "image/jpeg"),
    ],
)
def test_predict_accepts_pdf_png_jpg(client, name, content_type):
    r = client.post("/predict", files={"file": (name, b"content", content_type)})
    assert r.status_code == 200


def test_predict_rejects_empty_file(client):
    r = client.post("/predict", files={"file": ("facture.pdf", b"", "application/pdf")})
    assert r.status_code == 400
    assert r.json()["detail"] == "Fichier vide."


def test_predict_without_file_returns_422(client):
    assert client.post("/predict").status_code == 422


def test_predict_contract(client, pdf_bytes):
    r = client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "facture.pdf"
    assert body["pages_count"] == 1
    assert isinstance(body["pages"], list)

    page = body["pages"][0]
    assert page["page"] == 1
    assert page["error"] is None
    assert set(page["data"]) >= {"date_facture", "fournisseur", "client", "total_ttc", "tva"}
    assert page["data"]["fournisseur"] == "Acme SAS"


def test_predict_passes_filename_and_bytes_to_model(client, model_mock, pdf_bytes):
    client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    model_mock.predict_invoice.assert_called_once_with("facture.pdf", pdf_bytes)


def test_predict_multipage(client, model_mock, pdf_bytes):
    model_mock.predict_invoice.return_value = sample_result(pages=3)
    r = client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    body = r.json()
    assert body["pages_count"] == 3
    assert [p["page"] for p in body["pages"]] == [1, 2, 3]


def test_predict_returns_page_level_error(client, model_mock, pdf_bytes):
    result = sample_result()
    result["pages"][0]["error"] = "boom"
    result["pages"][0]["data"] = {
        "date_facture": None,
        "fournisseur": None,
        "client": None,
        "total_ttc": None,
        "tva": None,
    }
    model_mock.predict_invoice.return_value = result
    r = client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200
    page = r.json()["pages"][0]
    assert page["error"] == "boom"
    assert page["data"]["fournisseur"] is None


def test_predict_saves_result_in_mongo(client, db_mock, pdf_bytes):
    client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    db_mock.insert_one.assert_called_once()
    doc = db_mock.insert_one.call_args[0][0]
    assert doc["filename"] == "facture.pdf"
    assert doc["pages_count"] == 1


def test_predict_survives_mongo_failure(client, db_mock, pdf_bytes):
    db_mock.insert_one.side_effect = Exception("mongo down")
    r = client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200


def test_predict_model_failure_returns_json_500(client, model_mock, pdf_bytes):
    model_mock.predict_invoice.side_effect = ValueError("Format non supporté")
    r = client.post("/predict", files={"file": ("facture.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 500
    assert "Format non supporté" in r.json()["detail"]
