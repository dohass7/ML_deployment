"""Place ce fichier dans faceread/backend/tests/test_api.py"""
from PIL import Image


# ============================================================
# /health
# ============================================================

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["mongodb"] == "connected"
    assert "ViT ready" in body["model_status"]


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


# ============================================================
# /predict : validation des fichiers
# ============================================================

def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "image" in r.json()["detail"].lower()


def test_predict_rejects_pdf(client):
    r = client.post("/predict", files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 400


def test_predict_rejects_empty_file(client):
    r = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400
    assert r.json()["detail"] == "Image vide."


def test_predict_corrupt_image_returns_json_500(client):
    r = client.post("/predict", files={"file": ("bad.png", b"not an image", "image/png")})
    assert r.status_code == 500
    # Le front fait response.json() : l'erreur doit toujours être du JSON avec "detail"
    assert "detail" in r.json()


def test_predict_without_file_returns_422(client):
    assert client.post("/predict").status_code == 422


# ============================================================
# /predict : contrat avec le frontend
# ============================================================

def test_predict_contract(client, png_bytes, model_mock):
    r = client.post("/predict", files={"file": ("photo.png", png_bytes, "image/png")})
    assert r.status_code == 200

    body = r.json()
    assert set(body) == {"faces", "image"}
    assert isinstance(body["faces"], list)

    face = body["faces"][0]
    assert set(face) == {"face", "emotion", "confidence"}
    assert 0 <= face["confidence"] <= 1
    assert isinstance(body["image"], str) and body["image"]

    # Le modèle reçoit bien une image PIL en RGB
    (arg,), _ = model_mock.predict_emotion.call_args
    assert isinstance(arg, Image.Image) and arg.mode == "RGB"


def test_predict_no_face_contract(client, png_bytes, model_mock):
    """Documente le cas 'aucun visage'."""
    model_mock.predict_emotion.return_value = {"faces": [], "image": None}
    r = client.post("/predict", files={"file": ("photo.png", png_bytes, "image/png")})
    assert r.status_code == 200
    assert r.json()["faces"] == []


# ============================================================
# /predict : MongoDB et erreurs du modèle
# ============================================================

def test_predict_saves_result_in_mongo(client, png_bytes, db_mock):
    client.post("/predict", files={"file": ("photo.png", png_bytes, "image/png")})
    db_mock.insert_one.assert_called_once()
    doc = db_mock.insert_one.call_args[0][0]
    assert doc["filename"] == "photo.png"
    assert doc["faces_count"] == 1


def test_predict_survives_mongo_failure(client, png_bytes, db_mock):
    db_mock.insert_one.side_effect = Exception("mongo down")
    r = client.post("/predict", files={"file": ("photo.png", png_bytes, "image/png")})
    assert r.status_code == 200  # l'analyse ne doit pas échouer à cause de la base


def test_predict_model_error_returns_json_500(client, png_bytes, model_mock):
    model_mock.predict_emotion.side_effect = RuntimeError("boom")
    r = client.post("/predict", files={"file": ("photo.png", png_bytes, "image/png")})
    assert r.status_code == 500
    assert "boom" in r.json()["detail"]
