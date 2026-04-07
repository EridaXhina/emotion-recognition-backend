import cv2
import torch
import torch.nn as nn
import numpy as np

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Emotions
# -----------------------------
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# -----------------------------
# Model definition (DUHET IDENTIK)
# -----------------------------
class FER_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(64, 128, 5, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 3 * 3, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),

            nn.Linear(256, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.25),

            nn.Linear(512, 7)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# -----------------------------
# Load model
# -----------------------------
model = FER_CNN().to(device)
model.load_state_dict(torch.load("saved_models/face/face2.pt", map_location=device))
model.eval()

# -----------------------------
# Prediction function
# -----------------------------
def predict_face_emotion(image_bytes):
    try:
        # bytes -> numpy image
        img = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img, cv2.IMREAD_GRAYSCALE)

        if img is None:
            return "Invalid image"

        # preprocess (DUHET IDENTIK me training)
        img = cv2.resize(img, (48, 48))
        img = img / 255.0
        img = (img - 0.5) / 0.5  # normalize
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img)
            pred = torch.argmax(outputs, dim=1).item()

        return EMOTIONS[pred]

    except Exception as e:
        print("Prediction error:", e)
        return "Error"
