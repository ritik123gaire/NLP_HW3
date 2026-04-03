"""
Fine-tune a base encoder with LoRA (PEFT), evaluate on test, save predictions CSV.
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (
    ID_COL,
    LABEL_COL,
    MODEL_DISTILBERT,
    OUTPUTS_DIR,
    TEST_CSV,
    TEXT_COL,
    TRAIN_CSV,
    VAL_CSV,
)


class TextDataset(Dataset):
    """Tokenized rows for HF Trainer (labels included)."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.texts = df[TEXT_COL].tolist()
        self.labels = df[LABEL_COL].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
        )
        enc["labels"] = self.labels[idx]
        return enc


def _lora_target_modules(model_name: str) -> list[str]:
    name = model_name.lower()
    if "distilbert" in name:
        return ["q_lin", "v_lin"]
    return ["query", "value"]


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_pos = f1_score(labels, preds, pos_label=1, average="binary", zero_division=0)
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_hate": f1_pos}


@torch.no_grad()
def predict_test(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    texts = test_df[TEXT_COL].tolist()
    collator = DataCollatorWithPadding(tokenizer, padding=True, max_length=max_length)

    class InferDS(Dataset):
        def __len__(self):
            return len(texts)

        def __getitem__(self, i):
            return tokenizer(
                texts[i],
                truncation=True,
                max_length=max_length,
            )

    loader = DataLoader(
        InferDS(),
        batch_size=batch_size,
        collate_fn=collator,
    )
    logits_list = []
    model.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        logits_list.append(out.logits.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = np.argmax(logits, axis=-1)
    return preds, probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_DISTILBERT,
        help=f"HF model id (default {MODEL_DISTILBERT})",
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = args.model_name.split("/")[-1].replace("-", "_")
    out_dir = OUTPUTS_DIR / f"model_lora_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=_lora_target_modules(args.model_name),
        bias="none",
    )
    model = get_peft_model(base, lora_config)
    model.print_trainable_parameters()

    train_ds = TextDataset(train_df, tokenizer, args.max_length)
    val_ds = TextDataset(val_df, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer, padding=True, max_length=args.max_length)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=42,
    )

    trainer_kw = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    sig = inspect.signature(Trainer.__init__)
    if "processing_class" in sig.parameters:
        trainer_kw["processing_class"] = tokenizer
    elif "tokenizer" in sig.parameters:
        trainer_kw["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kw)

    trainer.train()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    preds, probs = predict_test(
        model, tokenizer, test_df, args.max_length, args.batch_size, device
    )

    gold = test_df[LABEL_COL].astype(int).values
    ids = test_df[ID_COL].values

    out_pred = OUTPUTS_DIR / f"predictions_ft_{slug}.csv"
    pd.DataFrame(
        {
            ID_COL: ids,
            "gold_label": gold,
            "prediction": preds,
            "prob_hate": probs[:, 1],
            "model_name": args.model_name,
        }
    ).to_csv(out_pred, index=False)
    print(f"Saved {out_pred}")

    acc = accuracy_score(gold, preds)
    f1m = f1_score(gold, preds, average="macro")
    f1h = f1_score(gold, preds, pos_label=1, average="binary", zero_division=0)
    print(f"Test accuracy={acc:.4f} macro_f1={f1m:.4f} f1_hate={f1h:.4f}")

    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))


if __name__ == "__main__":
    main()
