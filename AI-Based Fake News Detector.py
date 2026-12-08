"""
AI-Based Fake News Detector
Skills: Python, NLP, Pandas, NumPy, Scikit-learn, TF-IDF, Logistic Regression,
Random Forest, classification, train/test split, cross-validation, model evaluation.

Dataset format:
    CSV with columns: text,label
    Example labels: real/fake, true/false, 1/0

Run:
    python 01_fake_news_detector.py --data news.csv
    python 01_fake_news_detector.py --data news.csv --model random_forest
    python 01_fake_news_detector.py --data news.csv --predict "A sample news headline..."
"""

import argparse
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)


def clean_text(text):
    """Basic NLP preprocessing: lowercase, remove URLs, punctuation and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(path):
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Normalize common binary label names.
    label_map = {
        "real": 1, "true": 1, "1": 1, "reliable": 1,
        "fake": 0, "false": 0, "0": 0, "unreliable": 0
    }
    df["label"] = df["label"].map(label_map).fillna(df["label"])
    if df["label"].nunique() != 2:
        raise ValueError("This starter project expects exactly two classes (real/fake).")
    return df


def build_model(model_name):
    classifier = (
        RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
        if model_name == "random_forest"
        else LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english", max_features=30000,
            ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )),
        ("classifier", classifier)
    ])


def main():
    parser = argparse.ArgumentParser(description="Train and test a fake news classifier.")
    parser.add_argument("--data", required=True, help="Path to CSV containing text,label.")
    parser.add_argument("--model", choices=["logistic_regression", "random_forest"],
                        default="logistic_regression")
    parser.add_argument("--predict", help="Optional news text to classify after training.")
    parser.add_argument("--output", default="fake_news_model.joblib")
    args = parser.parse_args()

    data = load_dataset(args.data)
    X, y = data["text"], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = build_model(args.model)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nMODEL EVALUATION")
    print("----------------")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, average='binary', pos_label=1, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, average='binary', pos_label=1, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, predictions, average='binary', pos_label=1, zero_division=0):.4f}")
    print("\nClassification report:\n", classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

    # Cross-validation is run on the training partition only.
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_weighted")
    print(f"5-fold CV weighted F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    joblib.dump(model, args.output)
    print(f"\nSaved trained pipeline to: {args.output}")

    if args.predict:
        result = model.predict([clean_text(args.predict)])[0]
        label = "REAL / RELIABLE" if str(result) in ("1", "1.0") else "FAKE / UNRELIABLE"
        print(f"\nPrediction: {label}")
        print("Note: This is a model prediction, not a fact-check. Verify claims with trusted sources.")


if __name__ == "__main__":
    main()
