import numpy as np
import librosa
import tempfile
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from keras.models import load_model

# =========================
# CONFIG
# =========================
MODEL_PATH = "saved_models/audio/audio.h5"
EMOTIONS = ["angry", "fear", "happy", "neutral", "sad"]

SR = 22050
N_MELS = 64
MAX_LEN = 200

# =========================
# NGARKO MODELIN
# =========================
audio_model = load_model(MODEL_PATH)

# =========================
# INIT FastAPI
# =========================
app = FastAPI()

# 👇 Allow all origins (Next.js frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Funksioni për log-mel spectrogram nga bytes
# =========================
def extract_log_mel_bytes(audio_bytes):
    # shkruaj audio në temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(audio_bytes)
        path = f.name

    # load audio
    y, sr = librosa.load(path, sr=SR, mono=True)
    os.remove(path)

    # log-mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS,
        n_fft=2048, hop_length=512
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # normalize
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-9)

    # pad ose trim
    if log_mel.shape[1] < MAX_LEN:
        log_mel = np.pad(log_mel, ((0,0),(0,MAX_LEN-log_mel.shape[1])))
    else:
        log_mel = log_mel[:, :MAX_LEN]

    # shape (1, 64, 200, 1)
    return log_mel[np.newaxis, ..., np.newaxis]

# =========================
# Funksioni për parashikim
# =========================

def predict_audio_emotion(audio_bytes):
    x = extract_log_mel_bytes(audio_bytes)
    preds = audio_model.predict(x)[0]

    return {
        "angry": float(preds[0]),
        "fear": float(preds[1]),
        "happy": float(preds[2]),
        "neutral": float(preds[3]),
        "sad": float(preds[4]),
    }
