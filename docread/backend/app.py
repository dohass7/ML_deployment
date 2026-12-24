from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from database import collection
from model import predict_invoice, check_status
from schemas import PredictResponse, PageResult, AnalysisDocument


app = FastAPI(
    title="InvoiceRead API",
    version="1.0.0",
    description="Extraction d'informations sur factures / tickets (LLM vision)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    try:
        status = check_status()
    except Exception as e:
        status = f"unreachable ({e})"

    try:
        collection.count_documents({})
        mongo_status = "connected"
    except Exception as e:
        mongo_status = f"unreachable ({e})"

    return {
        "status": "healthy",
        "message": "Backend service is running",
        "model_status": status,
        "mongodb": mongo_status,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    if not file.content_type:
        raise HTTPException(400, "Type de fichier inconnu.")

    if not file.content_type.startswith(("image/", "application/pdf")):
        raise HTTPException(400, "Le fichier doit être une image ou un PDF.")

    try:
        print("FICHIER :", file.filename)
        print("CONTENT TYPE :", file.content_type)

        contents = file.file.read()

        if not contents:
            raise HTTPException(400, "Fichier vide.")

        result = predict_invoice(file.filename, contents)
        pages = [PageResult(**page) for page in result["pages"]]

        try:
            document = AnalysisDocument(
                filename=file.filename,
                upload_date=datetime.now(timezone.utc),
                pages_count=result["pages_count"],
                pages=pages,
            )
            collection.insert_one(document.model_dump())
        except Exception as e:
            print("MONGO INSERT ERROR :", e)

        return PredictResponse(
            filename=file.filename,
            pages_count=result["pages_count"],
            pages=pages,
        )

    except HTTPException:
        raise
    except Exception as e:
        print("ERREUR /predict :", e)
        raise HTTPException(500, f"Erreur pendant l'analyse du document : {e}")
