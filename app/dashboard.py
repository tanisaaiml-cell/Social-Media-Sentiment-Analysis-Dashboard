import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CLEAN_DATA_PATH, RAW_DATA_PATH
from src.preprocess import preprocess_data
from src.predict import predict_sentiment
from src.train_model import train_model

st.set_page_config(page_title="Social Media Sentiment Dashboard", page_icon="📊", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")
st.write("Analyze simulated social media posts and classify brand sentiment as positive, neutral, or negative.")

@st.cache_data
def load_data():
    if not CLEAN_DATA_PATH.exists():
        preprocess_data()
    return pd.read_csv(CLEAN_DATA_PATH)

with st.sidebar:
    st.header("Project Controls")
    if st.button("Train / Refresh Model"):
        with st.spinner("Training model..."):
            metrics = train_model()
        st.success(f"Model trained successfully. Accuracy: {metrics['accuracy']:.2%}")

    st.markdown("---")
    st.subheader("Dataset")
    st.caption(f"Raw data: {RAW_DATA_PATH.name}")
    st.caption(f"Clean data: {CLEAN_DATA_PATH.name}")

df = load_data()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Posts", len(df))
col2.metric("Positive", int((df["sentiment"] == "positive").sum()))
col3.metric("Neutral", int((df["sentiment"] == "neutral").sum()))
col4.metric("Negative", int((df["sentiment"] == "negative").sum()))

st.markdown("## 🔍 Predict Sentiment for a New Comment")
user_input = st.text_area("Enter a social media post/comment", "The delivery was late but customer support helped me quickly.")
if st.button("Predict Sentiment"):
    result = predict_sentiment(user_input)
    st.success(f"Predicted Sentiment: {result['sentiment'].upper()} | Confidence: {result['confidence']:.2%}")
    st.write("Cleaned text:", result["clean_text"])
    prob_df = pd.DataFrame({"Sentiment": list(result["probabilities"].keys()), "Probability": list(result["probabilities"].values())})
    st.plotly_chart(px.bar(prob_df, x="Sentiment", y="Probability", title="Prediction Confidence"), use_container_width=True)

st.markdown("## 📈 Dashboard Insights")
left, right = st.columns(2)

sentiment_counts = df["sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["sentiment", "count"]
with left:
    st.plotly_chart(px.pie(sentiment_counts, names="sentiment", values="count", title="Overall Sentiment Share", hole=0.35), use_container_width=True)

brand_sentiment = df.groupby(["brand", "sentiment"]).size().reset_index(name="count")
with right:
    st.plotly_chart(px.bar(brand_sentiment, x="brand", y="count", color="sentiment", barmode="group", title="Brand-wise Sentiment"), use_container_width=True)

source_sentiment = df.groupby(["source", "sentiment"]).size().reset_index(name="count")
st.plotly_chart(px.bar(source_sentiment, x="source", y="count", color="sentiment", title="Platform-wise Sentiment"), use_container_width=True)

st.markdown("## 🧾 Dataset Preview")
selected_sentiment = st.selectbox("Filter by sentiment", ["all", "positive", "neutral", "negative"])
if selected_sentiment != "all":
    preview_df = df[df["sentiment"] == selected_sentiment]
else:
    preview_df = df
st.dataframe(preview_df[["post_id", "source", "brand", "text", "clean_text", "sentiment", "likes", "shares", "comments"]].head(50), use_container_width=True)

st.markdown("## 💡 Business Insights")
negative_posts = int((df["sentiment"] == "negative").sum())
positive_posts = int((df["sentiment"] == "positive").sum())
if negative_posts > positive_posts:
    st.warning("Negative sentiment is higher than positive sentiment. The brand should inspect complaints and improve customer support.")
else:
    st.info("Positive sentiment is strong. The brand can highlight positive feedback in marketing and continue monitoring complaints.")
