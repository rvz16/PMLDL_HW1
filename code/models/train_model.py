# code/models/train_model.py
import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "model.joblib"

def main():
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    print("Dataset loaded. Feature count:", X.shape[1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # HistGradientBoostingClassifier works directly on raw numeric features
    pipeline = Pipeline([
        ("scaler", StandardScaler()),  # scaling still helps sometimes
        ("clf", HistGradientBoostingClassifier(max_depth=5, random_state=42))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    print("Test classification report:")
    print(classification_report(y_test, preds))

    joblib.dump({
        "model": pipeline,
        "feature_names": list(feature_names)
    }, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
