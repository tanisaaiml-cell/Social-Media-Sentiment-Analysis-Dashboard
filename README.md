# Social Media Sentiment Analysis Dashboard

A beginner-friendly, industry-oriented NLP and Machine Learning project that analyzes social media-style posts and predicts whether the sentiment is **positive**, **neutral**, or **negative**.

This project is designed as GitHub proof-of-work for placements, internships, and off-campus opportunities.

---

## Problem Statement

Companies receive thousands of posts, reviews, complaints, and comments every day. Manually reading all feedback is slow and difficult. This project solves that problem by using NLP and Machine Learning to automatically classify customer sentiment and show insights on an interactive dashboard.

---

## Industry Relevance

Brands such as Amazon, Flipkart, Zomato, Swiggy, Netflix, banks, startups, and political campaign teams use sentiment analysis to understand:

- customer satisfaction
- complaints and pain points
- brand reputation
- campaign performance
- product review trends
- support quality
- public reaction to announcements

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| NLP | Regex cleaning, stopword removal, TF-IDF |
| ML Model | Logistic Regression |
| Evaluation | Accuracy, classification report, confusion matrix |
| Dashboard | Streamlit, Plotly |
| Model Saving | Joblib |
| Version Control | Git and GitHub |

---

## Architecture

```text
Social Media Text Data
        ↓
Text Cleaning and Preprocessing
        ↓
TF-IDF Feature Extraction
        ↓
Logistic Regression Model
        ↓
Sentiment Prediction
        ↓
Streamlit Dashboard
        ↓
Business Insights
```

---

## Folder Structure

```text
Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/                         # Raw and cleaned CSV datasets
├── notebooks/                    # Optional notebook experiments
├── src/                          # Core ML source code
│   ├── create_dataset.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict.py
│   └── config.py
├── models/                       # Saved ML model and vectorizer
├── app/                          # Streamlit dashboard
│   └── dashboard.py
├── outputs/                      # Model metrics and reports
├── images/                       # Confusion matrix and chart images
├── docs/                         # Project explanation and interview notes
├── README.md
├── requirements.txt
├── .gitignore
└── main.py
```

---

## Installation

### Windows CMD

```bash
cd Social-Media-Sentiment-Analysis-Dashboard
py -3.11 -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Mac/Linux

```bash
cd Social-Media-Sentiment-Analysis-Dashboard
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

### 1. Create dataset

```bash
python -m src.create_dataset
```

### 2. Preprocess text

```bash
python -m src.preprocess
```

### 3. Train model

```bash
python -m src.train_model
```

### 4. Test prediction from terminal

```bash
python -m src.predict
```

### 5. Run full demo

```bash
python main.py
```

### 6. Launch dashboard

```bash
streamlit run app/dashboard.py
```

---

## Expected Outputs

After training, these files will be created:

```text
models/sentiment_model.joblib
models/tfidf_vectorizer.joblib
models/label_encoder.joblib
outputs/model_metrics.txt
images/confusion_matrix.png
images/sentiment_distribution.png
```

---

## Dashboard Features

- total social media post count
- positive, neutral, negative metrics
- new comment sentiment prediction
- prediction confidence chart
- sentiment distribution pie chart
- brand-wise sentiment comparison
- platform-wise sentiment comparison
- dataset preview and filtering
- business insight summary

---

## Results

The model is trained on a balanced synthetic social media dataset. It uses TF-IDF features and Logistic Regression to classify text into three sentiment classes.

Example prediction:

```text
Input: The delivery was super fast and the product quality is amazing!
Output: positive
```

---

## Screenshots to Add

Place your screenshots in the `images/` folder:

```text
images/dataset_preview.png
images/model_training_output.png
images/confusion_matrix.png
images/sentiment_distribution.png
images/dashboard_home.png
images/sample_prediction.png
images/github_repo_preview.png
```

Then show them in README like this:

```markdown
![Dashboard](images/dashboard_home.png)
![Confusion Matrix](images/confusion_matrix.png)
```

---

## Learning Outcomes

By completing this project, you will learn:

- how sentiment analysis works
- how to clean social media text
- how TF-IDF converts text into numerical features
- how to train a text classification model
- how to evaluate ML models
- how to build Streamlit dashboards
- how to publish a professional GitHub project

---

## GitHub Topics

Use these tags:

```text
machine-learning
nlp
sentiment-analysis
streamlit
python
data-science
social-media-analytics
text-classification
logistic-regression
tfidf
```

---

## Author

**Tanisa Das**  
Student | AIML | Data Science and Machine Learning Enthusiast

