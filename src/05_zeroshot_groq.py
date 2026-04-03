"""
Zero-shot classification via Groq OpenAI-compatible API.
Requires GROQ_API_KEY in environment or .env
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ID_COL, LABEL_COL, OUTPUTS_DIR, TEST_CSV, TEXT_COL, TRAIN_CSV
from src.llm_common import build_prompt, parse_label

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        help="Groq model id.",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.05)
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set GROQ_API_KEY in the environment or a .env file in the project root."
        )

    train_df = pd.read_csv(TRAIN_CSV)
    fallback = int(train_df[LABEL_COL].mean() >= 0.5)

    test_df = pd.read_csv(TEST_CSV)
    if args.max_rows:
        test_df = test_df.head(args.max_rows).copy()

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
    )

    rows = []
    parse_fail = 0

    for i, r in test_df.iterrows():
        text = str(r[TEXT_COL])
        prompt = build_prompt(text)
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=8,
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:
            raw = ""
            print(f"Error row {i}: {e}")
        label, _ = parse_label(raw)
        if label is None:
            parse_fail += 1
            label = fallback
        rows.append(
            {
                ID_COL: r[ID_COL],
                "gold_label": int(r[LABEL_COL]),
                "prediction": label,
                "raw_output": raw[:500],
                "model_name": f"groq:{args.model}",
            }
        )
        if args.sleep:
            time.sleep(args.sleep)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS_DIR / "predictions_zs_groq.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}; parse_failures={parse_fail}/{len(rows)}")


if __name__ == "__main__":
    main()
