"""
Aggregate metrics from saved prediction CSVs and write a single results table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import OUTPUTS_DIR

PREFERRED_ORDER = [
    "predictions_ft_distilbert_base_uncased.csv",
    "predictions_ft_roberta_base.csv",
    "predictions_zs_local.csv",
    "predictions_zs_groq.csv",
    "predictions_bow.csv",
    "predictions_baseline_majority.csv",
    "predictions_baseline_random.csv",
]


def _prediction_files() -> list[Path]:
    seen = set()
    out: list[Path] = []
    for name in PREFERRED_ORDER:
        p = OUTPUTS_DIR / name
        if p.exists():
            out.append(p)
            seen.add(name)
    for p in sorted(OUTPUTS_DIR.glob("predictions_*.csv")):
        if p.name in seen or p.name == "results_table.csv":
            continue
        out.append(p)
        seen.add(p.name)
    return out


def metrics_block(y_true, y_pred, prob_hate=None) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "f1_hate": f1_score(
            y_true, y_pred, pos_label=1, average="binary", zero_division=0
        ),
        "roc_auc": None,
        "pr_auc": None,
    }
    if prob_hate is not None:
        try:
            out["roc_auc"] = roc_auc_score(y_true, prob_hate)
        except ValueError:
            out["roc_auc"] = None
        try:
            out["pr_auc"] = average_precision_score(y_true, prob_hate)
        except ValueError:
            out["pr_auc"] = None
    return out


def main() -> None:
    rows = []
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for path in _prediction_files():
        fname = path.name
        df = pd.read_csv(path)
        y_true = df["gold_label"].astype(int).values
        y_pred = df["prediction"].astype(int).values
        prob = None
        if "prob_hate" in df.columns:
            prob = df["prob_hate"].astype(float).values
        m = metrics_block(y_true, y_pred, prob)
        model = df["model_name"].iloc[0] if "model_name" in df.columns else fname
        m["model"] = model
        m["pred_file"] = fname
        rows.append(m)

    if not rows:
        print("No prediction files found. Run training and baselines first.")
        return

    out = pd.DataFrame(rows)
    cols = [
        "model",
        "accuracy",
        "macro_f1",
        "f1_hate",
        "roc_auc",
        "pr_auc",
        "pred_file",
    ]
    out = out[cols]
    out_path = OUTPUTS_DIR / "results_table.csv"
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
