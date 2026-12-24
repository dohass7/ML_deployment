import io
from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from database import collection
from models import predict_emotion, check_status


app = FastAPI(
    title="FaceRead Emotion API",
    version="1.0.0"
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
        "mongodb": mongo_status
    }


def analyze(contents, filename):
    image = Image.open(io.BytesIO(contents))
    print("FORMAT IMAGE :", image.format)
    print("TAILLE IMAGE :", image.size)
    print("MODE IMAGE :", image.mode)

    result = predict_emotion(image)

    try:
        collection.insert_one({
            "filename": filename,
            "upload_date": datetime.now(timezone.utc),
            "faces_count": len(result["faces"]),
            "faces": result["faces"],
        })
    except Exception as e:
        print("MONGO INSERT ERROR :", e)

    return result


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type:
        raise HTTPException(status_code=400, detail="Type de fichier inconnu.")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image.")

    try:
        print("FICHIER :", file.filename)
        print("CONTENT TYPE :", file.content_type)

        contents = await file.read()

        if not contents:
            raise HTTPException(status_code=400, detail="Image vide.")

        result = await run_in_threadpool(analyze, contents, file.filename)

        print("RESULTAT ENVOYÉ AU FRONTEND :", {
            "faces": result["faces"],
            "image": (
                f"<base64 {len(result['image'])} caractères>"
                if result["image"] is not None
                else None
            )
        })

        return result

    except HTTPException:
        raise

    except Exception as e:
        print("ERREUR /predict :", e)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant l'analyse de l'image : {e}"
        )
