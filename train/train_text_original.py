import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from keras.models import Sequential
from keras.layers import Dense, Embedding, GlobalAveragePooling1D, Dropout, TextVectorization
from keras.callbacks import EarlyStopping
import joblib
import os

# 1. Load dataset
df = pd.read_csv(r"datasets\text\TextEmotionDataset.csv")
df["text"] = df["text"].astype(str).str.lower()

# 2. Encode labels
le_label = LabelEncoder()
df['label_encoded'] = le_label.fit_transform(df['label'])

# 3. Split train/test
X_train_text, X_test_text, Y_train, Y_test = train_test_split(
    df["text"].values, df["label_encoded"].values,
    test_size=0.2, random_state=42, stratify=df["label_encoded"]
)

# 4. Class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(Y_train),
    y=Y_train
)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# 5. Text vectorization
MAX_WORDS = 20000
MAX_LEN = 50

vectorize_layer = TextVectorization(
    max_tokens=MAX_WORDS,
    output_mode='int',
    output_sequence_length=MAX_LEN
)

# Adapt the vectorizer on training data
vectorize_layer.adapt(X_train_text)

# Transform texts to integer sequences
X_train = vectorize_layer(X_train_text)
X_test = vectorize_layer(X_test_text)

# 6. Build the model
num_classes = len(np.unique(Y_train))

model = Sequential([
    Embedding(input_dim=MAX_WORDS + 1, output_dim=32, input_length=MAX_LEN),
    GlobalAveragePooling1D(),

    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.3),

    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 7. Train model
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, Y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.2,
    verbose=1,
    callbacks=[early_stop],
    class_weight=class_weights
)

# 8. Plot Accuracy & Loss
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 9. Evaluate test set
loss, acc = model.evaluate(X_test, Y_test, verbose=0)
print("\nTest loss:", loss)
print("Test accuracy:", acc)

# 10. Example prediction
def predict_text_emotion(text):
    seq = vectorize_layer([text.lower()])
    preds = model.predict(seq)
    return le_label.inverse_transform([np.argmax(preds)])[0]

sample_text = "I feel very sad and disappointed"
print("Predicted emotion:", predict_text_emotion(sample_text))

# 11. Save model, vectorizer & label encoder
os.makedirs("saved_models", exist_ok=True)
model.save("saved_models/text_emotion_model.keras")
joblib.dump(vectorize_layer, "saved_models/vectorize_layer.pkl")
joblib.dump(le_label, "saved_models/le_label.pkl")
print("✅ Model, vectorizer & label encoder saved successfully!")
