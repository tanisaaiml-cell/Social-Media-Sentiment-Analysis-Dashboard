from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
IMAGES_DIR = BASE_DIR / "images"

RAW_DATA_PATH = DATA_DIR / "synthetic_social_media_posts.csv"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_social_media_posts.csv"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"
CONFUSION_MATRIX_PATH = IMAGES_DIR / "confusion_matrix.png"
SENTIMENT_CHART_PATH = IMAGES_DIR / "sentiment_distribution.png"
