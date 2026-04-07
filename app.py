from pyexpat import model
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tempfile
import os
import numpy as np
import librosa
from keras.models import load_model
from models.face_model import predict_face_emotion
from models.text_model import predict_text_emotion
from models.audio_model import predict_audio_emotion
from pydantic import BaseModel
from typing import Optional
class TextRequest(BaseModel):
    text: str

app = FastAPI(title="Multi-Modal Emotion API")

# ---- CORS për Next.js ----
origins = ["http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# ---- Endpoints ----
@app.get("/")
def home():
    return {"status": "Emotion API running "}

@app.post("/predict/face")
async def face(file: UploadFile = File(...)):
    image_bytes = await file.read()
    emotion = predict_face_emotion(image_bytes)

    return {
        emotion.lower(): 1.0
    }



@app.post("/predict/text")
def predict_text(req: TextRequest):
    emotion = predict_text_emotion(req.text)
    return {
        emotion.lower(): 1.0
    }


@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    emotion_probs = predict_audio_emotion(audio_bytes)
    return emotion_probs

from fastapi import Form

# -----------------------------
# Fusion endpoint
# -----------------------------
@app.post("/predict/fusion")
async def predict_fusion(
    text: Optional[str] = Form(None),
    file_audio: Optional[UploadFile] = File(None),
    file_face: Optional[UploadFile] = File(None)
):

    EMOTION_MAP = {
        "sad": "sadness",
        "sadness": "sadness",
        "happy": "happiness",
        "happiness": "happiness",
        "joy":"happiness",
        "angry": "anger",
        "anger": "anger",
        "fear": "fear",
        "neutral": "neutral",
        "surprise": "surprise",
        "disgust": "disgust"
    }

    WEIGHTS = {
        "text": 0.4,
        "face": 0.4,
        "audio": 0.2
    }

    modality_results = {}
    fusion_scores = {}

    # ---------- TEXT ----------
    if text:
        emo = predict_text_emotion(text)
        emo = EMOTION_MAP.get(emo.lower(), emo.lower())
        modality_results["text"] = {emo: 1.0}

    # ---------- AUDIO ----------
    if file_audio:
        audio_bytes = await file_audio.read()
        audio_probs = predict_audio_emotion(audio_bytes)  
        modality_results["audio"] = {
            EMOTION_MAP.get(k.lower(), k.lower()): float(v)
            for k, v in audio_probs.items()
        }

    # ---------- FACE ----------
    if file_face:
        face_bytes = await file_face.read()
        emo = predict_face_emotion(face_bytes)
        emo = EMOTION_MAP.get(emo.lower(), emo.lower())
        modality_results["face"] = {emo: 1.0}

    if not modality_results:
        raise HTTPException(status_code=400, detail="No input provided")

    # ---------- FUSION ----------
    for modality, emotions in modality_results.items():
        weight = WEIGHTS[modality]
        for emo, prob in emotions.items():
            fusion_scores[emo] = fusion_scores.get(emo, 0) + prob * weight

    # ---------- NORMALIZATION ----------
    total = sum(fusion_scores.values())
    for emo in fusion_scores:
        fusion_scores[emo] /= total

    final_emotion = max(fusion_scores, key=fusion_scores.get)
    final_confidence = fusion_scores[final_emotion]

    # ---------- RESPONSE ----------
    return {
        "modalities": modality_results,        # 0–1
        "fusion_scores": fusion_scores,        # 0–1
        "final_emotion": final_emotion,
        "final_confidence": final_confidence   # 0–1
    }