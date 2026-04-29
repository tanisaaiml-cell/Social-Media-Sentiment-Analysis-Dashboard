from joblib import load
from src.config import MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH
from src.preprocess import clean_text


def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists() or not LABEL_ENCODER_PATH.exists():
        from src.train_model import train_model
        train_model()
    model = load(MODEL_PATH)
    vectorizer = load(VECTORIZER_PATH)
    label_encoder = load(LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder


def predict_sentiment(text: str) -> dict:
    model, vectorizer, label_encoder = load_artifacts()
    cleaned = clean_text(text)
    text_tfidf = vectorizer.transform([cleaned])
    prediction = model.predict(text_tfidf)[0]
    probabilities = model.predict_proba(text_tfidf)[0]
    sentiment = label_encoder.inverse_transform([prediction])[0]
    confidence = float(max(probabilities))
    probability_map = {
        label: float(prob)
        for label, prob in zip(label_encoder.classes_, probabilities)
    }
    return {
        "text": text,
        "clean_text": cleaned,
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": probability_map,
    }


if __name__ == "__main__":
    user_text = input("Enter a social media comment: ")
    print(predict_sentiment(user_text))
