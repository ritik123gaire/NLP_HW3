"""
Bag-of-words (TF-IDF) + logistic regression; majority and random baselines with saved preds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ID_COL, LABEL_COL, OUTPUTS_DIR, TEST_CSV, TEXT_COL, TRAIN_CSV

RNG = np.random.RandomState(42)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--ngram-max", type=int, default=2)
    args = parser.parse_args()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train = train_df[TEXT_COL].astype(str)
    y_train = train_df[LABEL_COL].astype(int).values
    X_test = test_df[TEXT_COL].astype(str)
    y_test = test_df[LABEL_COL].astype(int).values

    vec = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        min_df=2,
    )
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:, 1]

    pd.DataFrame(
        {
            ID_COL: test_df[ID_COL],
            "gold_label": y_test,
            "prediction": pred,
            "prob_hate": proba,
            "model_name": "tfidf_logreg",
        }
    ).to_csv(OUTPUTS_DIR / "predictions_bow.csv", index=False)
    print(f"Saved {OUTPUTS_DIR / 'predictions_bow.csv'}")

    maj = int(y_train.mean() >= 0.5)
    majority_pred = np.full(len(test_df), maj, dtype=int)
    pd.DataFrame(
        {
            ID_COL: test_df[ID_COL],
            "gold_label": y_test,
            "prediction": majority_pred,
            "prob_hate": np.where(majority_pred == 1, 1.0, 0.0),
            "model_name": "majority_train",
        }
    ).to_csv(OUTPUTS_DIR / "predictions_baseline_majority.csv", index=False)

    rand_pred = RNG.randint(0, 2, size=len(test_df))
    pd.DataFrame(
        {
            ID_COL: test_df[ID_COL],
            "gold_label": y_test,
            "prediction": rand_pred,
            "prob_hate": np.where(rand_pred == 1, 1.0, 0.0),
            "model_name": "random_uniform",
        }
    ).to_csv(OUTPUTS_DIR / "predictions_baseline_random.csv", index=False)

    def report(name: str, p: np.ndarray):
        acc = accuracy_score(y_test, p)
        f1m = f1_score(y_test, p, average="macro")
        f1h = f1_score(y_test, p, pos_label=1, average="binary", zero_division=0)
        print(f"{name}: acc={acc:.4f} macro_f1={f1m:.4f} f1_hate={f1h:.4f}")

    report("BOW", pred)
    report("Majority", majority_pred)
    report("Random", rand_pred)


if __name__ == "__main__":
    main()
