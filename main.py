# ===============================
# Hate Speech Detection Project
# ===============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional

# -------------------------------
# NLTK Setup (Offline Safe)
# -------------------------------
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("hate_speech.csv")
print("\nDataset Loaded Successfully")
print(df.head())

# -------------------------------
# Proper Dataset Balancing
# -------------------------------
min_count = df['class'].value_counts().min()

df = df.groupby('class').apply(
    lambda x: x.sample(min_count, random_state=42)
).reset_index(drop=True)

print("\nBalanced Dataset Distribution:")
print(df['class'].value_counts())

# -------------------------------
# Text Cleaning (IMPORTANT FIX)
# -------------------------------
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

df['tweet'] = df['tweet'].apply(clean_text)

# -------------------------------
# Train-Test Split
# -------------------------------
X = df['tweet']
y = df['class']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Tokenization & Padding
# -------------------------------
tokenizer = Tokenizer(num_words=6000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_pad = pad_sequences(
    tokenizer.texts_to_sequences(X_train),
    maxlen=120,
    padding='post',
    truncating='post'
)

X_val_pad = pad_sequences(
    tokenizer.texts_to_sequences(X_val),
    maxlen=120,
    padding='post',
    truncating='post'
)

# -------------------------------
# Model Building
# -------------------------------
model = Sequential([
    Embedding(input_dim=6000, output_dim=64),
    Bidirectional(LSTM(32, return_sequences=False)),
    Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------------
# Model Training
# -------------------------------
history = model.fit(
    X_train_pad,
    y_train,
    validation_data=(X_val_pad, y_val),
    epochs=8,
    batch_size=32
)

# -------------------------------
# Accuracy Graph (NO GUI)
# -------------------------------
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("accuracy_plot.png")
plt.close()

print("\nAccuracy graph saved as accuracy_plot.png")

# -------------------------------
# Model Evaluation
# -------------------------------
loss, acc = model.evaluate(X_val_pad, y_val)
print("\nValidation Accuracy:", acc)

y_pred = np.argmax(model.predict(X_val_pad), axis=1)
print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# -------------------------------
# Live Prediction (IMPROVED)
# -------------------------------
label_map = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

CONFIDENCE_THRESHOLD = 0.6

while True:
    text = input("\nEnter a sentence (or type 'exit'): ")

    if text.lower() == 'exit':
        print("Program ended.")
        break

    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=120, padding='post')

    prediction = model.predict(pad, verbose=0)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    if confidence < CONFIDENCE_THRESHOLD:
        print("Prediction: Uncertain / Neutral")
    else:
        print(f"Prediction: {label_map[predicted_class]} (Confidence: {confidence:.2f})")
