"""
Load ucberkeley-dlab/measuring-hate-speech, aggregate to one row per comment_id,
stratified train/val/test split, save CSVs and summary stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Allow running as script from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (
    DATA_DIR,
    ID_COL,
    LABEL_COL,
    RANDOM_STATE,
    STATS_JSON,
    TEST_CSV,
    TEXT_COL,
    TRAIN_CSV,
    VAL_CSV,
)


def load_raw() -> pd.DataFrame:
    from datasets import load_dataset

    try:
        ds = load_dataset("ucberkeley-dlab/measuring-hate-speech", "binary")
    except Exception:
        ds = load_dataset("ucberkeley-dlab/measuring-hate-speech", "default")
    return ds["train"].to_pandas()


def aggregate_comment_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per comment_id with binary label."""
    if ID_COL not in df.columns:
        raise ValueError(f"Expected column {ID_COL}")

    # Resolve label column (binary config may use different names)
    if LABEL_COL in df.columns:
        label_series = df[LABEL_COL]
    elif "hate" in df.columns:
        label_series = df["hate"]
    elif "hate_speech_score" in df.columns:
        label_series = df["hate_speech_score"]
    elif "hatespeech" in df.columns:
        label_series = df["hatespeech"]
    else:
        raise ValueError(
            "No label column found; expected label, hate, hate_speech_score, or hatespeech"
        )

    tmp = df[[ID_COL, TEXT_COL]].copy()
    tmp["_y"] = label_series

    agg = (
        tmp.groupby(ID_COL, as_index=False)
        .agg({TEXT_COL: "first", "_y": "mean"})
        .rename(columns={"_y": "score"})
    )
    # Dataset card: hate_speech_score > 0.5 ≈ hate; same threshold on aggregated mean
    agg[LABEL_COL] = (agg["score"] > 0.5).astype(int)
    agg = agg.drop(columns=["score"])
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-comments",
        type=int,
        default=None,
        help="Optional cap on number of comments (stratified subsample).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction for test (default 0.2).",
    )
    parser.add_argument(
        "--val-fraction-of-train",
        type=float,
        default=0.1,
        help="Hold out this fraction of train for validation (default 0.1).",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    comments = aggregate_comment_level(df)
    comments = comments.dropna(subset=[TEXT_COL])
    comments[TEXT_COL] = comments[TEXT_COL].astype(str)

    if args.max_comments and len(comments) > args.max_comments:
        comments, _ = train_test_split(
            comments,
            train_size=args.max_comments,
            stratify=comments[LABEL_COL],
            random_state=RANDOM_STATE,
        )
        comments = comments.sort_values(ID_COL).reset_index(drop=True)

    train_val, test = train_test_split(
        comments,
        test_size=args.test_size,
        stratify=comments[LABEL_COL],
        random_state=RANDOM_STATE,
    )
    train, val = train_test_split(
        train_val,
        test_size=args.val_fraction_of_train,
        stratify=train_val[LABEL_COL],
        random_state=RANDOM_STATE,
    )

    train.to_csv(TRAIN_CSV, index=False)
    val.to_csv(VAL_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)

    def stats(name: str, part: pd.DataFrame) -> dict:
        vc = part[LABEL_COL].value_counts().sort_index()
        return {
            "split": name,
            "n_comments": int(len(part)),
            "n_label_0": int(vc.get(0, 0)),
            "n_label_1": int(vc.get(1, 0)),
            "prop_label_1": float(part[LABEL_COL].mean()),
        }

    summary = {
        "random_state": RANDOM_STATE,
        "splits": [stats("train", train), stats("val", val), stats("test", test)],
    }
    STATS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {TRAIN_CSV} ({len(train)} rows)")
    print(f"Wrote {VAL_CSV} ({len(val)} rows)")
    print(f"Wrote {TEST_CSV} ({len(test)} rows)")
    print(f"Wrote {STATS_JSON}")


if __name__ == "__main__":
    main()
