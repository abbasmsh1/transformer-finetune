"""Run inference with a fine-tuned model.

Usage:
    python predict.py --model out/ --text "great service"
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to fine-tuned model dir")
    ap.add_argument("--text", required=True, nargs="+", help="one or more texts")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()

    enc = tokenizer(list(args.text), truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)

    for text, p in zip(args.text, probs):
        top = int(p.argmax())
        print(f"{model.config.id2label[top]}\t{p[top]:.3f}\t{text}")


if __name__ == "__main__":
    main()
