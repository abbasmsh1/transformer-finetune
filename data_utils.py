"""CSV loading and label handling for fine-tuning."""
import csv
import random


def load_csv(path):
    """Read a CSV with 'text' and 'label' columns. Returns (texts, labels)."""
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(f"{path} must have 'text' and 'label' columns, got {reader.fieldnames}")
        for row in reader:
            text = (row["text"] or "").strip()
            label = (row["label"] or "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)
    if not texts:
        raise ValueError(f"{path} contains no usable rows")
    return texts, labels


def encode_labels(labels):
    """Map string labels to ids. Returns (ids, label2id, id2label)."""
    names = sorted(set(labels))
    label2id = {name: i for i, name in enumerate(names)}
    id2label = {i: name for name, i in label2id.items()}
    return [label2id[l] for l in labels], label2id, id2label


def train_val_split(texts, labels, val_ratio=0.2, seed=42):
    """Shuffled split. Returns (train_texts, train_labels, val_texts, val_labels)."""
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(len(idx) * val_ratio))
    val_idx, train_idx = set(idx[:cut]), idx[cut:]
    if not train_idx:
        raise ValueError("dataset too small to split")
    return (
        [texts[i] for i in train_idx],
        [labels[i] for i in train_idx],
        [texts[i] for i in sorted(val_idx)],
        [labels[i] for i in sorted(val_idx)],
    )
