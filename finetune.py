"""Fine-tune a Hugging Face encoder for text classification.

Usage:
    python finetune.py --model distilbert-base-uncased --data data/sample.csv --out out/
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
import torch

from data_utils import load_csv, encode_labels, train_val_split


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default="out/")
    args = ap.parse_args()

    texts, raw_labels = load_csv(args.data)
    label_ids, label2id, id2label = encode_labels(raw_labels)
    tr_x, tr_y, va_x, va_y = train_val_split(texts, label_ids)
    print(f"{len(tr_x)} train / {len(va_x)} val rows, {len(label2id)} classes: {list(label2id)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )

    enc = dict(truncation=True, padding=True, max_length=args.max_len)
    train_ds = TextDataset(tokenizer(tr_x, **enc), tr_y)
    val_ds = TextDataset(tokenizer(va_x, **enc), va_y)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=os.path.join(args.out, "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            learning_rate=args.lr,
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=10,
            report_to="none",
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    metrics = trainer.evaluate()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved model + eval report to {args.out}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
