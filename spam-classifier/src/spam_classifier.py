#!/usr/bin/env python3

import os
import zipfile
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
DATA_ZIP_NAME = "smsspamcollection.zip"
DATA_FILE = "SMSSpamCollection"
MODEL_PATH = "spam_pipeline.joblib"

def download_dataset():
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        r = requests.get(DATA_URL)
        with open(DATA_ZIP_NAME, "wb") as f:
            f.write(r.content)
        with zipfile.ZipFile(DATA_ZIP_NAME, "r") as z:
            z.extract(DATA_FILE)
        print("Downloaded and extracted dataset.")

def load_dataset():
    df = pd.read_csv(DATA_FILE, sep="\t", header=None, names=["label", "text"])
    df = df.dropna().reset_index(drop=True)
    return df

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(solver="liblinear"))
    ])

def train_and_evaluate(df):
    X = df["text"]
    y = (df["label"] == "spam").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    return pipeline

def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved as {MODEL_PATH}")

def main():
    download_dataset()
    df = load_dataset()
    model = train_and_evaluate(df)
    save_model(model)

if __name__ == "__main__":
    main()
