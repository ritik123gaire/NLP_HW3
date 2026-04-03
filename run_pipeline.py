"""
Run the full pipeline in order (data prep, both fine-tunes, baselines, metrics).
Zero-shot scripts are not run automatically (need local LLM / Groq); run them separately.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-comments", type=int, default=None)
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args()

    py = sys.executable
    prep = [py, str(ROOT / "src" / "01_prepare_data.py")]
    if args.max_comments:
        prep += ["--max-comments", str(args.max_comments)]
    run(prep)

    if not args.skip_train:
        run(
            [
                py,
                str(ROOT / "src" / "02_train_lora.py"),
                "--model-name",
                "distilbert-base-uncased",
            ]
        )
        run(
            [
                py,
                str(ROOT / "src" / "02_train_lora.py"),
                "--model-name",
                "roberta-base",
            ]
        )

    run([py, str(ROOT / "src" / "06_baselines.py")])
    run([py, str(ROOT / "src" / "07_metrics.py")])


if __name__ == "__main__":
    main()
