import os
import librosa
import numpy as np
import random
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

from keras.utils import to_categorical
from keras.models import Model
from keras.layers import (
    Input, Conv2D, MaxPooling2D, Reshape,
    Bidirectional, LSTM, Attention,
    Dense, Dropout, BatchNormalization,
    GlobalAveragePooling1D
)
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================
# CONFIG (RAVDESS)
# =========================
DATASET_PATH = "datasets/audio"
EMOTIONS = ["angry", "fear", "happy", "neutral", "sad"]

SR = 22050
N_MELS = 64
MAX_LEN = 200

BATCH_SIZE = 16
EPOCHS = 120

# =========================
# SAFE AUDIO AUGMENTATION
# =========================
def augment_audio(y, sr):
    if random.random() < 0.5:
        y = librosa.effects.time_stretch(
            y=y,
            rate=random.uniform(0.95, 1.05)
        )

    if random.random() < 0.3:
        noise = 0.002 * np.random.randn(len(y))
        y = y + noise

    return y

# =========================
# LOG-MEL EXTRACTION
# =========================
def extract_log_mel(path, augment=False):
    y, sr = librosa.load(path, sr=SR, mono=True)

    if augment:
        y = augment_audio(y, sr)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS,
        n_fft=2048,
        hop_length=512
    )

    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Normalization
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-9)

    # Pad / Trim
    if log_mel.shape[1] < MAX_LEN:
        log_mel = np.pad(
            log_mel,
            ((0, 0), (0, MAX_LEN - log_mel.shape[1]))
        )
    else:
        log_mel = log_mel[:, :MAX_LEN]

    return log_mel

# =========================
# LOAD DATASET
# =========================
X, y = [], []

for emotion in EMOTIONS:
    folder = os.path.join(DATASET_PATH, emotion)
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)

            # ORIGINAL
            X.append(extract_log_mel(path))
            y.append(emotion)

            # AUGMENT (1x)
            X.append(extract_log_mel(path, augment=True))
            y.append(emotion)

X = np.array(X)[..., np.newaxis]  # (samples, 64, 200, 1)
y = np.array(y)

print("📊 Dataset shape:", X.shape, y.shape)

# =========================
# LABEL ENCODING
# =========================
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# =========================
# CLASS WEIGHTS
# =========================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weights = dict(enumerate(class_weights))
print("⚖️ Class weights:", class_weights)

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

# =========================
# MODEL – CNN + BiLSTM + ATTENTION
# =========================
inputs = Input(shape=(N_MELS, MAX_LEN, 1))

x = Conv2D(32, (3,3), padding="same", activation="relu")(inputs)
x = BatchNormalization()(x)
x = MaxPooling2D((2,1))(x)

x = Conv2D(64, (3,3), padding="same", activation="relu")(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2,1))(x)

x = Reshape((x.shape[2], x.shape[1]*x.shape[3]))(x)

x = Bidirectional(LSTM(96, return_sequences=True))(x)
x = Dropout(0.3)(x)

x = Bidirectional(LSTM(48, return_sequences=True))(x)

x = Attention()([x, x])
x = GlobalAveragePooling1D()(x)

x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)

outputs = Dense(len(EMOTIONS), activation="softmax")(x)

model = Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(patience=15, restore_best_weights=True),
    ReduceLROnPlateau(patience=6, factor=0.5, min_lr=1e-6)
]

# =========================
# TRAIN
# =========================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks
)

# =========================
# SAVE MODEL
# =========================
os.makedirs("saved_models", exist_ok=True)
model.save("saved_models/audio.h5")

# =========================
# EVALUATION
# =========================
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n✅ Final Test Accuracy: {test_acc*100:.2f}%")

# =========================
# ACCURACY / LOSS PLOTS
# =========================
plt.figure(figsize=(14,5))

plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()

# =========================
# CONFUSION MATRIX
# =========================
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred)
labels = encoder.classes_

plt.figure(figsize=(8,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =========================
# CLASSIFICATION REPORT
# =========================
print("\n📄 Classification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=labels
))
