import base64
import io
import json
import os
import urllib.request

import pillow_heif
import pymupdf
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

LLAMA_URL = os.getenv("LLAMA_URL", "http://llama:8080")
MAX_SIDE = 1280
DPI = 80
MIN_TEXT_LENGTH = 200
FIELDS = ["date_facture", "fournisseur", "client", "total_ttc", "tva"]

PROMPT = """Tu es un expert comptable. Analyse cette facture et extrait uniquement ces 5 informations en JSON : date_facture, fournisseur, client, total_ttc, tva.

Distingue bien les deux entreprises :
- "fournisseur" : celui qui VEND et sera payé. Son nom est lié au logo, au SIRET, au numéro de TVA, à l'IBAN ou aux mentions légales en pied de page.
- "client" : celui qui ACHÈTE et doit payer. Son nom suit souvent "Facturé à", "Adressé à", "Client", "Doit" ou "Destinataire", ou figure seul dans le bloc adresse, souvent à droite.
- Le fournisseur et le client sont toujours différents.
- "Livré à" désigne l'adresse de livraison, pas forcément le client.
- Donne seulement le nom, sans l'adresse.

Autres champs :
- "date_facture" : date d'émission, au format JJ/MM/AAAA (pas la date d'échéance).
- "total_ttc" : montant total TTC, avec la devise si présente.
- "tva" : montant total de TVA, ou le taux si le montant est absent.

Si une information est absente, mets null.
"""
# - date_facture : date d'émission, au format JJ/MM/AAAA.
# - fournisseur : entreprise qui émet la facture, souvent en haut avec un logo.
# - client : destinataire, souvent près de "Adressé à", "Facturé à" ou "Client".
# - total_ttc : montant total TTC, avec la devise si présente.
# - tva : montant total de TVA, ou le taux si le montant est absent.
# Mets null pour toute information absente."""

SCHEMA = {
    "type": "object",
    "properties": {field: {"type": ["string", "null"]} for field in FIELDS},
    "required": FIELDS,
    "additionalProperties": False,
}


def check_status():
    with urllib.request.urlopen(f"{LLAMA_URL}/health", timeout=5):
        return "Qwen3-VL ready"


def image_content(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def load_pages(filename, file_bytes):
    if filename.lower().endswith(".pdf") or file_bytes[:5] == b"%PDF-":
        pages = []
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            for page in document:
                text = page.get_text(sort=True).strip()
                if len(text) >= MIN_TEXT_LENGTH and not page.get_images():
                    pages.append({"type": "text", "text": f"Facture :\n{text[:8000]}"})
                else:
                    pixmap = page.get_pixmap(dpi=DPI)
                    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                    pages.append(image_content(image))
        return pages

    try:
        return [image_content(Image.open(io.BytesIO(file_bytes)))]
    except Exception as e:
        raise ValueError(f"Format non supporté : {filename} : {e}")


def ask_model(content):
    payload = {
        "messages": [{
            "role": "user",
            "content": [content, {"type": "text", "text": PROMPT}],
        }],
        "temperature": 0,
        "max_tokens": 200,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "facture", "schema": SCHEMA},
        },
    }
    request = urllib.request.Request(
        f"{LLAMA_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def predict_invoice(filename: str, file_bytes: bytes) -> dict:
    pages = load_pages(filename, file_bytes)
    results = []

    for number, content in enumerate(pages, start=1):
        raw = None
        error = None
        data = {}

        try:
            raw = ask_model(content)
            data = json.loads(raw)
        except Exception as e:
            error = str(e)
            print(f"Erreur page {number} : {e}")

        print(f"Réponse page {number} : {(raw or '')[:200]}")

        results.append({
            "page": number,
            "data": {field: data.get(field) for field in FIELDS},
            "raw_response": raw,
            "error": error,
        })

    return {"pages_count": len(pages), "pages": results}
