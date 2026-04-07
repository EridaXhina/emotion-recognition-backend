from sre_parse import Tokenizer
from unittest.util import _MAX_LENGTH
import joblib
import numpy as np
from keras.models import load_model
  

# Ngarkojmë modelin dhe objektet ndihmëse
model = load_model("saved_models/text_emotion_model.keras")
vectorize_layer = joblib.load("saved_models/vectorize_layer.pkl")
label_encoder = joblib.load("saved_models/le_label.pkl")


def predict_text_emotion(text):
    # Përdor TextVectorization 
    seq = vectorize_layer([text.lower()])
    preds = model.predict(seq)
    emotion = label_encoder.inverse_transform([np.argmax(preds)])[0]
    return emotion
# Test
sample_text = "I feel very sad and disappointed"
print("Predicted emotion:", predict_text_emotion(sample_text))
