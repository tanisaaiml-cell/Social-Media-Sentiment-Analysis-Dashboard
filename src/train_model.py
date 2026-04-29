import pandas as pd
import matplotlib.pyplot as plt
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import (
    MODELS_DIR, OUTPUTS_DIR, IMAGES_DIR, MODEL_PATH, VECTORIZER_PATH,
    LABEL_ENCODER_PATH, METRICS_PATH, CONFUSION_MATRIX_PATH, SENTIMENT_CHART_PATH
)
from src.preprocess import preprocess_data


def train_model() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = preprocess_data()
    X = df["clean_text"]
    y = df["sentiment"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)

    dump(model, MODEL_PATH)
    dump(vectorizer, VECTORIZER_PATH)
    dump(label_encoder, LABEL_ENCODER_PATH)

    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    display.plot(values_format="d")
    plt.title("Sentiment Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()

    sentiment_counts = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"])
    sentiment_counts.plot(kind="bar")
    plt.title("Sentiment Distribution in Dataset")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Posts")
    plt.tight_layout()
    plt.savefig(SENTIMENT_CHART_PATH, dpi=150)
    plt.close()

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("Social Media Sentiment Analysis - Model Metrics\n")
        file.write("=" * 55 + "\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write(report)

    return {"accuracy": accuracy, "classification_report": report}


if __name__ == "__main__":
    result = train_model()
    print("Model trained successfully.")
    print(f"Accuracy: {result['accuracy']:.2%}")
    print(result["classification_report"])
