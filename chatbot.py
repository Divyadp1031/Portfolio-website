
import json
import random
import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path


# Find project files
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_model"
DATASET_PATH = BASE_DIR / "dataset" / "intent.json"


# Load the trained model and preprocessing tools
model = tf.keras.models.load_model(
    MODEL_DIR / "neurochat.keras"
)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.joblib"
)


# Load possible chatbot responses
with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

intents = {
    intent["tag"]: intent["responses"]
    for intent in dataset["intents"]
}


# Predict and respond
def get_response(message: str):
    if not message.strip():
        return {
            "reply": "Please enter a question.",
            "intent": None,
            "confidence": 0.0
        }

    # Convert the question into TF-IDF features
    features = vectorizer.transform([message]).toarray()

    # Predict intent probabilities
    probabilities = model.predict(features, verbose=0)[0]

    # Find the most likely intent
    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])

    predicted_intent = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    # Reject uncertain predictions
    if confidence < 0.50:
        return {
            "reply": "I'm not sure I understand. Could you rephrase your question?",
            "intent": None,
            "confidence": round(confidence, 4)
        }

    # Select an answer for the predicted intent
    response = random.choice(intents[predicted_intent])

    return {
        "reply": response,
        "intent": predicted_intent,
        "confidence": round(confidence, 4)
    }
