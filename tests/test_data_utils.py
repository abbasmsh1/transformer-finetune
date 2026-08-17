import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import load_csv, encode_labels, train_val_split


def _write(content):
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
    f.write(content)
    f.close()
    return f.name


def test_load_and_encode():
    path = _write("text,label\nhello,pos\nbad day,neg\ngreat,pos\n")
    texts, labels = load_csv(path)
    assert texts == ["hello", "bad day", "great"]
    ids, label2id, id2label = encode_labels(labels)
    assert label2id == {"neg": 0, "pos": 1}
    assert ids == [1, 0, 1]
    assert id2label[0] == "neg"


def test_missing_columns_rejected():
    path = _write("body,tag\nx,y\n")
    with pytest.raises(ValueError):
        load_csv(path)


def test_split_covers_all_rows():
    texts = [f"t{i}" for i in range(10)]
    labels = list(range(10))
    tr_x, tr_y, va_x, va_y = train_val_split(texts, labels, val_ratio=0.2)
    assert len(tr_x) == 8 and len(va_x) == 2
    assert sorted(tr_x + va_x) == sorted(texts)
