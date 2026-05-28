import os
import io
import time
import pickle
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
from model import MachineFaultCNN
from preprocess import preprocess_wav


app = FastAPI(
    title="Machine Fault Recognition API",
    description="Classifies industrial machine audio into 6 fault classes",
    version="1.0.0"
)

LABELS = {
    0: "Machine 1 - Normal",
    1: "Machine 1 - Abnormal",
    2: "Machine 2 - Normal",
    3: "Machine 2 - Abnormal",
    4: "Machine 3 - Normal",
    5: "Machine 3 - Abnormal",
}

# Load model once at startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = MachineFaultCNN(num_classes=6).to(device)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

device = torch.device("cpu")  # CPU for Docker
model  = MachineFaultCNN(num_classes=6).to(device)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_cpu.pkl")

with open(MODEL_PATH, "rb") as f:
    state_dict = pickle.load(f)

model.load_state_dict(state_dict)
model.eval()
print(f"Model loaded on {device}")

class PredictionResponse(BaseModel):
    class_id:    int
    class_name:  str
    confidence:  float
    time_ms:     float
    all_probs:   List[float]



@app.get("/")
def root():
    return {
        "message": "Machine Fault Recognition API",
        "docs":    "/docs",
        "health":  "/health"
    }


@app.get("/health")
def health():
    return {
        "status":  "ok",
        "device":  str(device),
        "model":   "ResidualCNN-4block",
        "classes": len(LABELS)
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):

    if not file.filename.endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only .wav files are supported"
        )

    audio_bytes = await file.read()

    t_start = time.time()

    try:
        mel    = preprocess_wav(audio_bytes)
        tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)
            pred   = probs.argmax(1).item()
            conf   = probs[0][pred].item()

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    t_end  = time.time()
    elapsed_ms = round((t_end - t_start) * 1000, 2)

    return PredictionResponse(
        class_id   = pred,
        class_name = LABELS[pred],
        confidence = round(conf, 4),
        time_ms    = elapsed_ms,
        all_probs  = [round(p, 4) for p in probs[0].tolist()]
    )


@app.post("/predict_batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    results = []

    for file in files:
        audio_bytes = await file.read()
        t_start     = time.time()

        try:
            mel    = preprocess_wav(audio_bytes)
            tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(tensor)
                probs  = torch.softmax(logits, dim=1)
                pred   = probs.argmax(1).item()
                conf   = probs[0][pred].item()

            results.append({
                "filename":   file.filename,
                "class_id":   pred,
                "class_name": LABELS[pred],
                "confidence": round(conf, 4),
                "time_ms":    round((time.time()-t_start)*1000, 2)
            })

        except Exception as e:
            results.append({
                "filename": file.filename,
                "error":    str(e)
            })

    return {"predictions": results, "total": len(results)}
