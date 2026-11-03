
import json
import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.utils import to_categorical


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "intent.json"
MODEL_DIR = BASE_DIR /  "saved_model"
MODEL_DIR.mkdir(exist_ok=True)


# 2. Load the dataset
with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

texts = []
labels = []

for intent in dataset["intents"]:
    for pattern in intent["patterns"]:
        texts.append(pattern)
        labels.append(intent["tag"])

print("Total questions:", len(texts))
print("Total intents:", len(set(labels)))


# 3. Convert text into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(texts).toarray()


# 4. Convert intent names into numeric labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

# Convert labels into one-hot encoded vectors
y = to_categorical(y, num_classes=len(label_encoder.classes_))


# 5. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)


# 6. Build the neural network
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(len(label_encoder.classes_), activation="softmax")
])


# 7. Configure the model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# 8. Train the model
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)


# 9. Evaluate using test data
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"\nTest loss: {loss:.4f}")
print(f"Test accuracy: {accuracy:.2%}")


# 10. Save the trained model and text-processing tools
model.save(MODEL_DIR / "neurochat.keras")

joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

joblib.dump(
    label_encoder,
    MODEL_DIR / "label_encoder.joblib"
)

print("\nTraining completed!")
print("Saved model and preprocessing files in:", MODEL_DIR)
