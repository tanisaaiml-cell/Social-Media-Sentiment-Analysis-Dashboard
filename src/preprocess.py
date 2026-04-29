import re
import pandas as pd
from src.config import RAW_DATA_PATH, CLEAN_DATA_PATH
from src.create_dataset import create_and_save_dataset

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "to", "of", "in", "on", "for", "with", "is",
    "are", "was", "were", "be", "been", "being", "this", "that", "it", "my", "i", "me", "we",
    "our", "you", "your", "they", "them", "from", "at", "by", "as", "so", "very", "really"
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [word for word in text.split() if word not in STOPWORDS and len(word) > 1]
    return " ".join(words)


def preprocess_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        create_and_save_dataset()

    df = pd.read_csv(RAW_DATA_PATH)
    df = df.dropna(subset=["text", "sentiment"])
    df["clean_text"] = df["text"].apply(clean_text)
    df.to_csv(CLEAN_DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    cleaned_df = preprocess_data()
    print(f"Cleaned dataset saved at: {CLEAN_DATA_PATH}")
    print(cleaned_df[["text", "clean_text", "sentiment"]].head())
