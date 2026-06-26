"""
train_model.py  –  Health Risk Prediction Model Training
=========================================================
Run:
    python train_model.py --data Health_Risk_Dataset.csv

Outputs (saved to same directory):
    best_model.pkl
    label_encoder.pkl
    feature_names.pkl
"""

import argparse
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score


CONSCIOUSNESS_MAP = {"A": 0, "C": 0, "P": 1, "V": 2, "U": 3}
TARGET_CLASSES    = ["Normal", "Low", "Medium", "High"]   # ordinal order


def load_and_preprocess(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Patient_ID"], errors="ignore")

    df["Consciousness"] = df["Consciousness"].map(CONSCIOUSNESS_MAP)

    le = LabelEncoder()
    le.fit(TARGET_CLASSES)
    df["Risk_Level"] = le.transform(df["Risk_Level"])

    X = df.drop(columns=["Risk_Level"])
    y = df["Risk_Level"]
    return X, y, le


def build_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, random_state=42
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
        ]),
    }


def evaluate_models(models, X_train, y_train, X_test, y_test, cv_folds=5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}

    print("\n" + "=" * 65)
    print(f"{'MODEL':<25} {'CV Acc':>10} {'±':>6} {'Test Acc':>10}")
    print("=" * 65)

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, model.predict(X_test))

        results[name] = {
            "model":    model,
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "test_acc": test_acc,
        }
        print(f"{name:<25} {cv_scores.mean():>10.4f} {cv_scores.std():>6.4f} {test_acc:>10.4f}")

    print("=" * 65)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train Health Risk ML models")
    parser.add_argument("--data",  default="Health_Risk_Dataset.csv", help="Path to CSV dataset")
    parser.add_argument("--out",   default=".",                        help="Output directory for artifacts")
    parser.add_argument("--folds", default=5, type=int,                help="Cross-validation folds")
    args = parser.parse_args()

    print(f"Loading data from: {args.data}")
    X, y, le = load_and_preprocess(args.data)
    print(f"Dataset shape   : {X.shape}  |  Target classes: {le.classes_}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models  = build_models()
    results = evaluate_models(models, X_train, y_train, X_test, y_test, args.folds)

    best_name = max(results, key=lambda k: results[k]["test_acc"])
    best      = results[best_name]
    print(f"\n✅  Best model : {best_name}")
    print(f"   Test Acc   : {best['test_acc']:.4f}")
    print(f"   CV Acc     : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")

    best_model = best["model"]
    y_pred     = best_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(best_model,      os.path.join(args.out, "best_model.pkl"))
    joblib.dump(le,              os.path.join(args.out, "label_encoder.pkl"))
    joblib.dump(list(X.columns), os.path.join(args.out, "feature_names.pkl"))
    print(f"\n📦  Artifacts saved to: {os.path.abspath(args.out)}/")


if __name__ == "__main__":
    main()
