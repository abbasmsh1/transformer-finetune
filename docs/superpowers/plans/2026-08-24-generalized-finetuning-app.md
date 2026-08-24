# Generalized Fine-Tuning App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `transformer-finetune` from a fixed BERT-classification/CSV CLI into a local app (CLI + web dashboard) that fine-tunes any HF text model, on any of four task types, from arbitrary tabular data.

**Architecture:** A `JobSpec` (task, model, method, data+column-map, hyperparams, output dir) is the single contract the CLI and dashboard both build and hand to `core/trainer.py`. Task-specific behavior (model class, dataset building, metrics) lives in one `TaskAdapter` per task type, looked up by name from a registry — nothing else branches on task type. Training always runs as a subprocess (`python train.py --config <spec>.json`) so it can be cancelled and log-streamed without blocking the dashboard server.

**Tech Stack:** Python, `transformers`, `torch`, `peft` (LoRA/QLoRA), `bitsandbytes` (QLoRA only), `psutil` (device memory probing), `seqeval` (token classification metrics), `rouge_score` (seq2seq metrics, optional), `fastapi` + `uvicorn` (dashboard), `pytest`.

**Spec:** `docs/superpowers/specs/2026-08-24-generalized-finetuning-app-design.md`

## Global Constraints

- Compute is local/self-hosted only — no cloud GPU integration (spec: Scope).
- Task types: `classification`, `token_classification`, `seq2seq`, `causal_lm` — no others (spec: Task adapters).
- Methods: `full`, `lora`, `qlora`, `auto` — `auto` picks the cheapest that fits, in that order (spec: Method selection).
- Cost heuristic is bytes/param: full=16, lora=3, qlora=1; `auto` requires fit under 80% of detected device budget (spec: Method selection).
- QLoRA requires CUDA; an explicit `qlora` request on CPU/MPS downgrades to `lora` with a logged warning (spec: Method selection).
- Malformed/empty data rows are dropped silently but counted and logged, never hard-fail the whole load (spec: Data loading, point 4).
- The default test suite requires no GPU and no network download (spec: Testing) — existing repo convention, `tests/test_data_utils.py` already follows it.
- `api/` and `web/` (the existing Vercel HF-Inference demo) are never modified by this plan (spec: Scope, out of scope).
- Every run writes `out/<run_id>/manifest.json` self-documenting the resolved spec + status + metrics (spec: CLI & job config).

---

## File Structure

```
core/
  __init__.py
  device_probe.py           # Task 1
  method_select.py           # Task 2
  data_loader.py              # Task 3
  task_adapters/
    __init__.py                # Task 4 (registry), grows in Tasks 5, 10, 11, 12
    base.py                     # Task 4
    classification.py            # Task 5
    token_classification.py       # Task 10
    seq2seq.py                     # Task 11
    causal_lm.py                    # Task 12
  job.py                      # Task 6
  trainer.py                   # Task 7
train.py                     # Task 8 (replaces finetune.py)
predict.py                    # Task 9 (rewritten in place)
dashboard/
  __init__.py
  runner.py                   # Task 13
  server.py                    # Task 14
  static/
    index.html                  # Task 15
tests/
  test_device_probe.py          # Task 1
  test_method_select.py          # Task 2
  test_data_loader.py             # Task 3
  test_task_adapters.py            # Task 4
  test_classification_adapter.py    # Task 5
  test_job.py                        # Task 6
  test_trainer.py                     # Task 7
  test_train_cli.py                    # Task 8
  test_predict_cli.py                   # Task 9
  test_token_classification_adapter.py   # Task 10
  test_seq2seq_adapter.py                 # Task 11
  test_causal_lm_adapter.py                # Task 12
  test_dashboard_runner.py                  # Task 13
  test_dashboard_server.py                   # Task 14
  test_e2e_slow.py                            # Task 17
finetune.py, data_utils.py    # DELETED in Task 16
tests/test_data_utils.py      # DELETED in Task 16
```

---

### Task 1: Device probing

**Files:**
- Create: `core/__init__.py` (empty)
- Create: `core/device_probe.py`
- Test: `tests/test_device_probe.py`

**Interfaces:**
- Produces: `Device` dataclass with fields `kind: str` (`"cuda"|"mps"|"cpu"`), `available_bytes: int`, `index: int`. `probe_device() -> Device`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_device_probe.py
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.device_probe import Device, probe_device


def test_cuda_detected_uses_gpu_total_memory():
    fake_props = type("P", (), {"total_memory": 24 * 1024**3})()
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.get_device_properties", return_value=fake_props):
        d = probe_device()
    assert d == Device(kind="cuda", available_bytes=24 * 1024**3, index=0)


def test_mps_detected_uses_system_ram():
    fake_vm = type("VM", (), {"available": 16 * 1024**3})()
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=True), \
         patch("psutil.virtual_memory", return_value=fake_vm):
        d = probe_device()
    assert d == Device(kind="mps", available_bytes=16 * 1024**3, index=0)


def test_cpu_fallback_uses_system_ram():
    fake_vm = type("VM", (), {"available": 8 * 1024**3})()
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False), \
         patch("psutil.virtual_memory", return_value=fake_vm):
        d = probe_device()
    assert d == Device(kind="cpu", available_bytes=8 * 1024**3, index=0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_device_probe.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.device_probe'`

- [ ] **Step 3: Write the implementation**

```python
# core/device_probe.py
"""Detect the available compute device and its memory budget."""
from dataclasses import dataclass

import psutil
import torch


@dataclass
class Device:
    kind: str  # "cuda" | "mps" | "cpu"
    available_bytes: int
    index: int = 0


def probe_device() -> Device:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return Device(kind="cuda", available_bytes=props.total_memory, index=0)
    if torch.backends.mps.is_available():
        return Device(kind="mps", available_bytes=psutil.virtual_memory().available, index=0)
    return Device(kind="cpu", available_bytes=psutil.virtual_memory().available, index=0)
```

- [ ] **Step 4: Add `psutil` to requirements and run tests**

Add `psutil>=5.9` to `requirements.txt`, then:
Run: `pip install -r requirements.txt && pytest tests/test_device_probe.py -v`
Expected: PASS (all 3 tests)

- [ ] **Step 5: Commit**

```bash
git add core/__init__.py core/device_probe.py tests/test_device_probe.py requirements.txt
git commit -m "feat: add device probing (cuda/mps/cpu + memory budget)"
```

---

### Task 2: Method selection (full/LoRA/QLoRA)

**Files:**
- Create: `core/method_select.py`
- Test: `tests/test_method_select.py`

**Interfaces:**
- Consumes: `core.device_probe.Device`
- Produces: `MethodSelectionError(Exception)`, `MethodDecision` dataclass (`method: str`, `reason: str`, `warnings: list[str]`), `estimate_bytes(num_params: int, method: str) -> int`, `select_method(requested: str, num_params: int, device: Device) -> MethodDecision`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_method_select.py
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.device_probe import Device
from core.method_select import MethodDecision, MethodSelectionError, estimate_bytes, select_method


def test_estimate_bytes_ordering():
    n = 1_000_000
    assert estimate_bytes(n, "qlora") < estimate_bytes(n, "lora") < estimate_bytes(n, "full")


def test_auto_picks_full_when_it_fits():
    device = Device(kind="cuda", available_bytes=100 * 1024**3)
    decision = select_method("auto", num_params=1_000_000_000, device=device)  # needs ~16GB full
    assert decision.method == "full"


def test_auto_falls_back_to_lora_when_full_does_not_fit():
    device = Device(kind="cuda", available_bytes=10 * 1024**3)
    # 1B params: full=16GB (too big), lora=3GB (fits under 8GB budget)
    decision = select_method("auto", num_params=1_000_000_000, device=device)
    assert decision.method == "lora"


def test_auto_falls_back_to_qlora_when_only_qlora_fits():
    device = Device(kind="cuda", available_bytes=3 * 1024**3)
    # 1B params: full=16GB, lora=3GB (both too big), qlora=1GB fits under 2.4GB budget
    decision = select_method("auto", num_params=1_000_000_000, device=device)
    assert decision.method == "qlora"


def test_auto_raises_when_nothing_fits():
    device = Device(kind="cuda", available_bytes=1024)
    with pytest.raises(MethodSelectionError, match="needs ~"):
        select_method("auto", num_params=1_000_000_000, device=device)


def test_explicit_qlora_on_cpu_downgrades_to_lora_with_warning():
    device = Device(kind="cpu", available_bytes=100 * 1024**3)
    decision = select_method("qlora", num_params=1_000_000, device=device)
    assert decision.method == "lora"
    assert any("qlora" in w.lower() for w in decision.warnings)


def test_explicit_qlora_on_cpu_raises_if_lora_also_does_not_fit():
    device = Device(kind="cpu", available_bytes=1024)
    with pytest.raises(MethodSelectionError, match="needs ~"):
        select_method("qlora", num_params=1_000_000_000, device=device)


def test_explicit_full_respected_even_if_tight():
    device = Device(kind="cuda", available_bytes=100 * 1024**3)
    decision = select_method("full", num_params=1_000_000, device=device)
    assert decision.method == "full"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_method_select.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.method_select'`

- [ ] **Step 3: Write the implementation**

```python
# core/method_select.py
"""Decide full vs LoRA vs QLoRA from model size and detected device."""
from dataclasses import dataclass, field

from core.device_probe import Device

BYTES_PER_PARAM = {"full": 16, "lora": 3, "qlora": 1}
BUDGET_FRACTION = 0.8
METHOD_ORDER = ["full", "lora", "qlora"]


class MethodSelectionError(Exception):
    pass


@dataclass
class MethodDecision:
    method: str
    reason: str
    warnings: list = field(default_factory=list)


def estimate_bytes(num_params: int, method: str) -> int:
    return num_params * BYTES_PER_PARAM[method]


def _budget(device: Device) -> int:
    return int(device.available_bytes * BUDGET_FRACTION)


def _fits(num_params: int, method: str, device: Device) -> bool:
    return estimate_bytes(num_params, method) <= _budget(device)


def _sizing_error(num_params: int, method: str, device: Device) -> MethodSelectionError:
    needed_gb = estimate_bytes(num_params, method) / 1024**3
    have_gb = device.available_bytes / 1024**3
    return MethodSelectionError(
        f"model needs ~{needed_gb:.1f} GB for method '{method}', only {have_gb:.1f} GB "
        f"available on {device.kind} — try a smaller model, a cheaper method, or free up memory"
    )


def select_method(requested: str, num_params: int, device: Device) -> MethodDecision:
    warnings = []

    if requested == "qlora" and device.kind != "cuda":
        warnings.append(f"qlora requires CUDA, device is '{device.kind}' — downgrading to lora")
        requested = "lora"

    if requested == "auto":
        for method in METHOD_ORDER:
            if method == "qlora" and device.kind != "cuda":
                continue
            if _fits(num_params, method, device):
                return MethodDecision(method=method, reason=f"cheapest method that fits on {device.kind}", warnings=warnings)
        raise _sizing_error(num_params, "qlora" if device.kind == "cuda" else "lora", device)

    if not _fits(num_params, requested, device):
        raise _sizing_error(num_params, requested, device)

    return MethodDecision(method=requested, reason="explicitly requested", warnings=warnings)
```

- [ ] **Step 4: Add `peft` to requirements and run tests**

Add `peft>=0.11` to `requirements.txt` (used later by adapters, not by this file directly, but this task is where the LoRA-related dependency set starts).
Run: `pip install -r requirements.txt && pytest tests/test_method_select.py -v`
Expected: PASS (all 8 tests)

- [ ] **Step 5: Commit**

```bash
git add core/method_select.py tests/test_method_select.py requirements.txt
git commit -m "feat: add device- and size-aware method selection (full/lora/qlora)"
```

---

### Task 3: Generalized data loading + column mapping

**Files:**
- Create: `core/data_loader.py`
- Test: `tests/test_data_loader.py`

**Interfaces:**
- Produces: `LoadedData` dataclass (`rows: list[dict]`, `dropped: int`), `load_rows(path: str, fmt: str) -> list[dict]`, `resolve_column_map(required: dict, available_columns: set, column_map: dict) -> dict`, `apply_column_map_and_validate(rows: list[dict], required: dict, resolved_map: dict) -> LoadedData`, `train_val_split(rows: list[dict], val_ratio: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_data_loader.py
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.data_loader import (
    LoadedData,
    apply_column_map_and_validate,
    load_rows,
    resolve_column_map,
    train_val_split,
)


def _write(content, suffix):
    f = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, newline="")
    f.write(content)
    f.close()
    return f.name


def test_load_rows_csv():
    path = _write("text,label\nhello,pos\ngreat,pos\n", ".csv")
    rows = load_rows(path, "csv")
    assert rows == [{"text": "hello", "label": "pos"}, {"text": "great", "label": "pos"}]


def test_load_rows_jsonl():
    path = _write('{"text": "hello", "label": "pos"}\n{"text": "bad", "label": "neg"}\n', ".jsonl")
    rows = load_rows(path, "jsonl")
    assert rows == [{"text": "hello", "label": "pos"}, {"text": "bad", "label": "neg"}]


def test_resolve_column_map_defaults_to_verbatim_name():
    resolved = resolve_column_map({"text": "input text", "label": "class"}, {"text", "label"}, {})
    assert resolved == {"text": "text", "label": "label"}


def test_resolve_column_map_uses_explicit_mapping():
    resolved = resolve_column_map({"text": "input text"}, {"review_text"}, {"text": "review_text"})
    assert resolved == {"text": "review_text"}


def test_resolve_column_map_raises_when_unresolvable():
    with pytest.raises(ValueError, match="text"):
        resolve_column_map({"text": "input text"}, {"other_col"}, {})


def test_apply_column_map_renames_and_drops_bad_rows():
    rows = [
        {"review_text": "great", "sentiment": "pos"},
        {"review_text": "", "sentiment": "pos"},  # empty required field -> dropped
        {"review_text": "bad", "sentiment": ""},  # empty required field -> dropped
        {"review_text": "ok", "sentiment": "neu"},
    ]
    resolved_map = {"text": "review_text", "label": "sentiment"}
    result = apply_column_map_and_validate(rows, {"text": "", "label": ""}, resolved_map)
    assert isinstance(result, LoadedData)
    assert result.rows == [{"text": "great", "label": "pos"}, {"text": "ok", "label": "neu"}]
    assert result.dropped == 2


def test_train_val_split_covers_all_rows_deterministically():
    rows = [{"text": f"t{i}"} for i in range(10)]
    train, val = train_val_split(rows, val_ratio=0.2, seed=42)
    assert len(train) == 8 and len(val) == 2
    assert sorted(r["text"] for r in train + val) == sorted(r["text"] for r in rows)
    train2, val2 = train_val_split(rows, val_ratio=0.2, seed=42)
    assert train == train2 and val == val2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.data_loader'`

- [ ] **Step 3: Write the implementation**

```python
# core/data_loader.py
"""Format-agnostic row loading, column mapping, and splitting for fine-tuning data."""
import csv
import json
import random
from dataclasses import dataclass


@dataclass
class LoadedData:
    rows: list
    dropped: int


def load_rows(path: str, fmt: str) -> list:
    if fmt == "csv":
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    if fmt == "jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raise ValueError(f"unsupported data format '{fmt}', expected 'csv' or 'jsonl'")


def resolve_column_map(required: dict, available_columns: set, column_map: dict) -> dict:
    resolved = {}
    missing = []
    for logical_name in required:
        if logical_name in column_map:
            resolved[logical_name] = column_map[logical_name]
        elif logical_name in available_columns:
            resolved[logical_name] = logical_name
        else:
            missing.append(logical_name)
    if missing:
        raise ValueError(
            f"could not resolve column(s) {missing} — pass --map {missing[0]}=<your column name>"
        )
    return resolved


def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, list):
        return len(value) == 0
    return False


def apply_column_map_and_validate(rows: list, required: dict, resolved_map: dict) -> LoadedData:
    out = []
    dropped = 0
    for row in rows:
        mapped = {logical: row.get(actual) for logical, actual in resolved_map.items()}
        if any(_is_empty(mapped[logical]) for logical in required):
            dropped += 1
            continue
        out.append(mapped)
    return LoadedData(rows=out, dropped=dropped)


def train_val_split(rows: list, val_ratio: float = 0.2, seed: int = 42):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(len(idx) * val_ratio))
    val_idx, train_idx = sorted(idx[:cut]), idx[cut:]
    if not train_idx:
        raise ValueError("dataset too small to split")
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_loader.py -v`
Expected: PASS (all 7 tests)

- [ ] **Step 5: Commit**

```bash
git add core/data_loader.py tests/test_data_loader.py
git commit -m "feat: add format-agnostic data loading with column mapping"
```

---

### Task 4: Task adapter base class + registry

**Files:**
- Create: `core/task_adapters/__init__.py`
- Create: `core/task_adapters/base.py`
- Test: `tests/test_task_adapters.py`

**Interfaces:**
- Consumes: `core.method_select.select_method`, `core.device_probe.Device`
- Produces: `TaskAdapter` (ABC) with class attributes `name: str`, `model_class: type`, `required_columns: dict`, `trainer_cls`, `training_args_cls`, `predict_with_generate: bool`, abstract methods `build_dataset`, `data_collator`, `compute_metrics`, `postprocess_prediction`; concrete method `load_model(self, model_id, method, device, **model_kwargs)`. `estimate_param_count(model_class, config) -> int`. Registry functions in `__init__.py`: `register(adapter)`, `get_adapter(name) -> TaskAdapter`, `available_tasks() -> list[str]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_task_adapters.py
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.device_probe import Device
from core.task_adapters import available_tasks, get_adapter, register
from core.task_adapters.base import TaskAdapter, estimate_param_count


class _FakeParam:
    def __init__(self, n):
        self._n = n

    def numel(self):
        return self._n


class _FakeModel:
    def __init__(self, n_params=1000):
        self._params = [_FakeParam(n_params)]

    def parameters(self):
        return self._params


class _FakeAdapter(TaskAdapter):
    name = "fake"
    model_class = MagicMock()
    required_columns = {"text": "input"}

    def build_dataset(self, rows, column_map, tokenizer):
        raise NotImplementedError

    def data_collator(self, tokenizer):
        raise NotImplementedError

    def compute_metrics(self, eval_pred):
        raise NotImplementedError

    def postprocess_prediction(self, raw_output):
        raise NotImplementedError


def test_estimate_param_count_sums_numel():
    model_class = MagicMock()
    model_class.from_config.return_value = _FakeModel(n_params=42)
    with patch("torch.device"):
        count = estimate_param_count(model_class, config=object())
    assert count == 42


def test_registry_register_and_get():
    adapter = _FakeAdapter()
    register(adapter)
    assert get_adapter("fake") is adapter
    assert "fake" in available_tasks()


def test_registry_unknown_task_raises():
    with pytest.raises(ValueError, match="unknown task"):
        get_adapter("does-not-exist")


def test_load_model_wraps_with_peft_when_method_is_lora():
    adapter = _FakeAdapter()
    fake_model = _FakeModel(n_params=1000)
    adapter.model_class.from_pretrained = MagicMock(return_value=fake_model)
    adapter.model_class.from_config = MagicMock(return_value=_FakeModel(n_params=1000))

    device = Device(kind="cuda", available_bytes=1000 * 1024**3)
    with patch("torch.device"), \
         patch("core.task_adapters.base.AutoConfig.from_pretrained", return_value=object()), \
         patch("core.task_adapters.base.get_peft_model", return_value="wrapped-model") as wrap:
        model, decision = adapter.load_model("some/model", method="lora", device=device)

    wrap.assert_called_once()
    assert model == "wrapped-model"
    assert decision.method == "lora"


def test_load_model_returns_bare_model_when_method_is_full():
    adapter = _FakeAdapter()
    fake_model = _FakeModel(n_params=1000)
    adapter.model_class.from_pretrained = MagicMock(return_value=fake_model)
    adapter.model_class.from_config = MagicMock(return_value=_FakeModel(n_params=1000))

    device = Device(kind="cuda", available_bytes=1000 * 1024**3)
    with patch("torch.device"), \
         patch("core.task_adapters.base.AutoConfig.from_pretrained", return_value=object()):
        model, decision = adapter.load_model("some/model", method="full", device=device)

    assert model is fake_model
    assert decision.method == "full"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_task_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.task_adapters'`

- [ ] **Step 3: Write the implementation**

```python
# core/task_adapters/base.py
"""Shared interface every task type (classification, seq2seq, ...) implements."""
from abc import ABC, abstractmethod

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, Trainer, TrainingArguments

from core.method_select import select_method


def estimate_param_count(model_class, config) -> int:
    """Count params without downloading weights, via a meta-device instantiation."""
    with torch.device("meta"):
        model = model_class.from_config(config)
    return sum(p.numel() for p in model.parameters())


class TaskAdapter(ABC):
    name: str
    model_class: type
    required_columns: dict
    trainer_cls = Trainer
    training_args_cls = TrainingArguments
    predict_with_generate = False

    def load_model(self, model_id: str, method: str, device, **model_kwargs):
        config = AutoConfig.from_pretrained(model_id)
        num_params = estimate_param_count(self.model_class, config)
        decision = select_method(method, num_params, device)

        load_kwargs = dict(model_kwargs)
        if decision.method == "qlora":
            load_kwargs.update(load_in_4bit=True, device_map="auto")

        model = self.model_class.from_pretrained(model_id, **load_kwargs)

        if decision.method in ("lora", "qlora"):
            model = get_peft_model(model, LoraConfig(task_type=None, target_modules=None))

        return model, decision

    @abstractmethod
    def build_dataset(self, rows: list, column_map: dict, tokenizer):
        ...

    @abstractmethod
    def data_collator(self, tokenizer):
        ...

    @abstractmethod
    def compute_metrics(self, eval_pred) -> dict:
        ...

    @abstractmethod
    def postprocess_prediction(self, raw_output):
        ...
```

```python
# core/task_adapters/__init__.py
"""Registry mapping task-type names to their TaskAdapter instance."""
from core.task_adapters.base import TaskAdapter

_REGISTRY = {}


def register(adapter: TaskAdapter) -> None:
    _REGISTRY[adapter.name] = adapter


def get_adapter(name: str) -> TaskAdapter:
    if name not in _REGISTRY:
        raise ValueError(f"unknown task '{name}', choices: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available_tasks() -> list:
    return sorted(_REGISTRY)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_task_adapters.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add core/task_adapters/__init__.py core/task_adapters/base.py tests/test_task_adapters.py
git commit -m "feat: add TaskAdapter base class, param-count estimation, and registry"
```

---

### Task 5: Classification adapter (ports existing behavior)

**Files:**
- Create: `core/task_adapters/classification.py`
- Modify: `core/task_adapters/__init__.py` (register the adapter on import)
- Test: `tests/test_classification_adapter.py`

**Interfaces:**
- Consumes: `core.task_adapters.base.TaskAdapter`
- Produces: `ClassificationAdapter` registered under name `"classification"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_classification_adapter.py
import os
import sys
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.task_adapters import get_adapter
from core.task_adapters.classification import ClassificationAdapter


def test_registered_as_classification():
    assert isinstance(get_adapter("classification"), ClassificationAdapter)


def test_compute_metrics_matches_accuracy_and_macro_f1():
    adapter = ClassificationAdapter()
    logits = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]])
    labels = np.array([0, 1, 1])
    metrics = adapter.compute_metrics((logits, labels))
    assert metrics["accuracy"] == 2 / 3
    assert "macro_f1" in metrics


def test_build_dataset_encodes_labels_and_tokenizes():
    adapter = ClassificationAdapter()
    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}
    rows = [{"text": "great", "label": "pos"}]
    ds = adapter.build_dataset(rows, column_map={"text": "text", "label": "label"}, tokenizer=tokenizer)
    assert len(ds) == 1
    assert ds.label2id == {"pos": 0}
    item = ds[0]
    assert item["labels"].item() == 0


def test_postprocess_prediction_returns_label_and_score():
    adapter = ClassificationAdapter()
    adapter.id2label = {0: "neg", 1: "pos"}
    import torch
    logits = torch.tensor([[0.1, 0.9]])
    result = adapter.postprocess_prediction(logits)
    assert result == [{"label": "pos", "score": pytest_approx := result[0]["score"]}]
    assert result[0]["score"] > 0.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_classification_adapter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.task_adapters.classification'`

- [ ] **Step 3: Write the implementation**

```python
# core/task_adapters/classification.py
"""Sequence classification: text -> one of N labels (today's use case, generalized)."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification

from core.task_adapters.base import TaskAdapter


class _ClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, label_ids, label2id, id2label):
        self.encodings = encodings
        self.label_ids = label_ids
        self.label2id = label2id
        self.id2label = id2label

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.label_ids[i])
        return item


class ClassificationAdapter(TaskAdapter):
    name = "classification"
    model_class = AutoModelForSequenceClassification
    required_columns = {"text": "input text", "label": "class label"}

    def build_dataset(self, rows: list, column_map: dict, tokenizer):
        texts = [r["text"] for r in rows]
        labels = [r["label"] for r in rows]
        names = sorted(set(labels))
        label2id = {name: i for i, name in enumerate(names)}
        id2label = {i: name for name, i in label2id.items()}
        label_ids = [label2id[l] for l in labels]

        encodings = tokenizer(texts, truncation=True, padding=True, max_length=256)
        return _ClassificationDataset(encodings, label_ids, label2id, id2label)

    def data_collator(self, tokenizer):
        return None  # default collation via Trainer is sufficient for padded tensors

    def compute_metrics(self, eval_pred) -> dict:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    def postprocess_prediction(self, raw_output):
        probs = torch.softmax(raw_output, dim=-1)
        results = []
        for row in probs:
            top = int(row.argmax())
            results.append({"label": self.id2label[top], "score": float(row[top])})
        return results


from core.task_adapters import register  # noqa: E402

register(ClassificationAdapter())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_classification_adapter.py -v`
Expected: PASS (all 4 tests). Note the `test_postprocess_prediction_returns_label_and_score` test uses a walrus assignment purely to read back the score already asserted equal — if this trips a lint rule, simplify to two separate asserts (`result[0]["label"] == "pos"` and `result[0]["score"] > 0.5`) instead.

- [ ] **Step 5: Ensure the adapter registers itself on import**

Add to `core/task_adapters/__init__.py`, at the bottom (after `available_tasks`):

```python
from core.task_adapters import classification  # noqa: E402,F401
```

Run: `pytest tests/test_classification_adapter.py tests/test_task_adapters.py -v`
Expected: PASS (import order: `classification.py` imports `register` from `__init__.py`, which must therefore already define `register` above this import line — confirmed by Task 4's file already defining `register`/`get_adapter`/`available_tasks` before this new import is appended).

- [ ] **Step 6: Commit**

```bash
git add core/task_adapters/classification.py core/task_adapters/__init__.py tests/test_classification_adapter.py
git commit -m "feat: add classification task adapter, port existing accuracy/F1 logic"
```

---

### Task 6: JobSpec + manifest

**Files:**
- Create: `core/job.py`
- Test: `tests/test_job.py`

**Interfaces:**
- Consumes: `core.task_adapters.get_adapter`
- Produces: `JobSpecError(ValueError)`, `JobSpec` dataclass (`task, model_id, method, data_path, data_format, column_map, epochs, batch, lr, max_len, output_dir`) with `.validate()`, `.to_dict()`, `JobSpec.from_dict(d)`; `make_run_id(spec) -> str`; `write_manifest(run_dir, spec, status, extra=None)`; `read_manifest(run_dir) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_job.py
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.job import JobSpec, JobSpecError, make_run_id, read_manifest, write_manifest


def _valid_spec(data_path):
    return JobSpec(
        task="classification",
        model_id="distilbert-base-uncased",
        method="auto",
        data_path=data_path,
        data_format="csv",
        column_map={},
        epochs=3,
        batch=16,
        lr=None,
        max_len=256,
        output_dir="out/",
    )


def test_to_dict_and_from_dict_round_trip(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    restored = JobSpec.from_dict(spec.to_dict())
    assert restored == spec


def test_validate_passes_for_good_spec(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    _valid_spec(str(data_file)).validate()  # should not raise


def test_validate_rejects_unknown_task(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    spec.task = "not-a-real-task"
    with pytest.raises(JobSpecError, match="unknown task"):
        spec.validate()


def test_validate_rejects_missing_data_file():
    spec = _valid_spec("/does/not/exist.csv")
    with pytest.raises(JobSpecError, match="data file"):
        spec.validate()


def test_validate_rejects_bad_format(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    spec.data_format = "xml"
    with pytest.raises(JobSpecError, match="format"):
        spec.validate()


def test_validate_rejects_bad_method(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    spec.method = "yolo"
    with pytest.raises(JobSpecError, match="method"):
        spec.validate()


def test_make_run_id_is_stable_for_same_spec(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    assert make_run_id(spec) == make_run_id(spec)


def test_write_and_read_manifest(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    spec = _valid_spec(str(data_file))
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    write_manifest(str(run_dir), spec, status="completed", extra={"metrics": {"accuracy": 0.9}})
    manifest = read_manifest(str(run_dir))
    assert manifest["status"] == "completed"
    assert manifest["spec"]["task"] == "classification"
    assert manifest["metrics"] == {"accuracy": 0.9}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_job.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.job'`

- [ ] **Step 3: Write the implementation**

```python
# core/job.py
"""JobSpec: the single config object the CLI and dashboard both build and hand to the trainer."""
import dataclasses
import hashlib
import json
import os
import time

from core.task_adapters import available_tasks, get_adapter

VALID_FORMATS = {"csv", "jsonl"}
VALID_METHODS = {"auto", "full", "lora", "qlora"}


class JobSpecError(ValueError):
    pass


@dataclasses.dataclass
class JobSpec:
    task: str
    model_id: str
    method: str
    data_path: str
    data_format: str
    column_map: dict
    epochs: int
    batch: int
    lr: float
    max_len: int
    output_dir: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "JobSpec":
        return cls(**d)

    def validate(self) -> None:
        if self.task not in available_tasks():
            raise JobSpecError(f"unknown task '{self.task}', choices: {available_tasks()}")
        get_adapter(self.task)  # exercised for its own sake: raises the same way if registry disagrees
        if self.data_format not in VALID_FORMATS:
            raise JobSpecError(f"unsupported data format '{self.data_format}', choices: {sorted(VALID_FORMATS)}")
        if self.method not in VALID_METHODS:
            raise JobSpecError(f"unknown method '{self.method}', choices: {sorted(VALID_METHODS)}")
        if not os.path.exists(self.data_path):
            raise JobSpecError(f"data file not found: {self.data_path}")


def make_run_id(spec: JobSpec) -> str:
    digest = hashlib.sha256(json.dumps(spec.to_dict(), sort_keys=True).encode()).hexdigest()[:8]
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{digest}"


def write_manifest(run_dir: str, spec: JobSpec, status: str, extra: dict = None) -> None:
    manifest = {"spec": spec.to_dict(), "status": status}
    manifest.update(extra or {})
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def read_manifest(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "manifest.json")) as f:
        return json.load(f)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_job.py -v`
Expected: PASS (all 8 tests). Note: `test_make_run_id_is_stable_for_same_spec` relies on `time.strftime` producing the same second-resolution timestamp for two calls made microseconds apart in the same test — this is true in practice (a test runs far faster than 1 second) but is technically timestamp-order-dependent; if it ever flakes, change `make_run_id` to accept an injected timestamp for testability rather than reading the clock internally.

- [ ] **Step 5: Commit**

```bash
git add core/job.py tests/test_job.py
git commit -m "feat: add JobSpec with validation and run manifest read/write"
```

---

### Task 7: Trainer orchestration

**Files:**
- Create: `core/trainer.py`
- Test: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `core.job.JobSpec`, `core.job.write_manifest`, `core.data_loader.*`, `core.task_adapters.get_adapter`, `core.device_probe.probe_device`
- Produces: `run(spec: JobSpec) -> dict` (returns final metrics), `ProgressCallback` (a `transformers.TrainerCallback` writing `progress.json`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trainer.py
import json
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.job import JobSpec
from core.trainer import run


def _spec(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,pos\nb,neg\nc,pos\nd,neg\ne,pos\n")
    return JobSpec(
        task="classification",
        model_id="fake/model",
        method="full",
        data_path=str(data_file),
        data_format="csv",
        column_map={},
        epochs=1,
        batch=2,
        lr=2e-5,
        max_len=16,
        output_dir=str(tmp_path / "out"),
    )


def test_run_writes_running_then_completed_manifest(tmp_path):
    spec = _spec(tmp_path)
    fake_adapter = MagicMock()
    fake_adapter.load_model.return_value = (MagicMock(), MagicMock(method="full", warnings=[]))
    fake_adapter.build_dataset.return_value = MagicMock(__len__=lambda self: 4)
    fake_adapter.data_collator.return_value = None
    fake_adapter.compute_metrics.return_value = {"accuracy": 1.0}
    fake_adapter.predict_with_generate = False
    fake_adapter.trainer_cls = MagicMock()
    fake_trainer_instance = fake_adapter.trainer_cls.return_value
    fake_trainer_instance.evaluate.return_value = {"accuracy": 1.0}

    with patch("core.trainer.get_adapter", return_value=fake_adapter), \
         patch("core.trainer.AutoTokenizer") as tok, \
         patch("core.trainer.probe_device"):
        tok.from_pretrained.return_value = MagicMock()
        metrics = run(spec)

    run_dirs = os.listdir(spec.output_dir)
    assert len(run_dirs) == 1
    manifest_path = os.path.join(spec.output_dir, run_dirs[0], "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert manifest["status"] == "completed"
    assert metrics == {"accuracy": 1.0}


def test_run_marks_failed_on_exception(tmp_path):
    spec = _spec(tmp_path)
    with patch("core.trainer.get_adapter", side_effect=RuntimeError("boom")):
        try:
            run(spec)
        except RuntimeError:
            pass

    run_dirs = os.listdir(spec.output_dir)
    manifest_path = os.path.join(spec.output_dir, run_dirs[0], "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert manifest["status"] == "failed"
    assert "boom" in manifest["error"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_trainer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.trainer'`

- [ ] **Step 3: Write the implementation**

```python
# core/trainer.py
"""Orchestrates one full fine-tuning run from a JobSpec: data -> model -> train -> save."""
import json
import os
import traceback

from transformers import AutoTokenizer, TrainerCallback, TrainingArguments

from core.data_loader import apply_column_map_and_validate, load_rows, resolve_column_map, train_val_split
from core.device_probe import probe_device
from core.job import JobSpec, make_run_id, write_manifest
from core.task_adapters import get_adapter


class ProgressCallback(TrainerCallback):
    def __init__(self, progress_path: str):
        self.progress_path = progress_path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.progress_path, "w") as f:
            json.dump({"step": state.global_step, "epoch": state.epoch, "log": logs or {}}, f)


def run(spec: JobSpec) -> dict:
    os.makedirs(spec.output_dir, exist_ok=True)
    run_id = make_run_id(spec)
    run_dir = os.path.join(spec.output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    write_manifest(run_dir, spec, status="running")

    try:
        adapter = get_adapter(spec.task)
        device = probe_device()

        raw_rows = load_rows(spec.data_path, spec.data_format)
        available_columns = set(raw_rows[0].keys()) if raw_rows else set()
        resolved_map = resolve_column_map(adapter.required_columns, available_columns, spec.column_map)
        loaded = apply_column_map_and_validate(raw_rows, adapter.required_columns, resolved_map)
        train_rows, val_rows = train_val_split(loaded.rows)

        tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
        model, decision = adapter.load_model(spec.model_id, spec.method, device)

        train_ds = adapter.build_dataset(train_rows, resolved_map, tokenizer)
        val_ds = adapter.build_dataset(val_rows, resolved_map, tokenizer)

        training_args_kwargs = dict(
            output_dir=os.path.join(run_dir, "checkpoints"),
            num_train_epochs=spec.epochs,
            per_device_train_batch_size=spec.batch,
            learning_rate=spec.lr,
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=10,
            report_to="none",
        )
        if adapter.predict_with_generate:
            # Only Seq2SeqTrainingArguments accepts this kwarg; adapter.predict_with_generate
            # is only True for adapters whose training_args_cls is Seq2SeqTrainingArguments,
            # so it's never passed to the plain TrainingArguments used by other adapters.
            training_args_kwargs["predict_with_generate"] = True
        training_args = adapter.training_args_cls(**training_args_kwargs)
        trainer = adapter.trainer_cls(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=adapter.data_collator(tokenizer),
            compute_metrics=adapter.compute_metrics,
            callbacks=[ProgressCallback(os.path.join(run_dir, "progress.json"))],
        )
        trainer.train()
        metrics = trainer.evaluate()

        with open(os.path.join(run_dir, "eval.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        model.save_pretrained(run_dir)
        tokenizer.save_pretrained(run_dir)

        write_manifest(run_dir, spec, status="completed", extra={
            "metrics": metrics,
            "method_used": decision.method,
            "method_warnings": decision.warnings,
        })
        return metrics
    except Exception as exc:
        write_manifest(run_dir, spec, status="failed", extra={"error": f"{exc}\n{traceback.format_exc()}"})
        raise
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_trainer.py -v`
Expected: PASS (both tests). Note `spec.lr` is set explicitly in the test fixture (`2e-5`) — `training_args_cls` requires a numeric `learning_rate`; the CLI (Task 8) is responsible for filling in a method-appropriate default when the user leaves `--lr` unset, `core/trainer.py` itself never defaults it.

- [ ] **Step 5: Commit**

```bash
git add core/trainer.py tests/test_trainer.py
git commit -m "feat: add trainer orchestration (data -> model -> train -> manifest)"
```

---

### Task 8: CLI — `train.py`

**Files:**
- Create: `train.py` (repo root)
- Delete: `finetune.py` (superseded; deletion happens in Task 16 alongside the rest of the migration, not here — `train.py` and `finetune.py` briefly coexist)
- Test: `tests/test_train_cli.py`

**Interfaces:**
- Consumes: `core.job.JobSpec`, `core.job.JobSpecError`, `core.trainer.run`, `core.method_select.BYTES_PER_PARAM` keys for the `--method` choices
- Produces: `build_spec_from_args(args) -> JobSpec`, `main(argv=None) -> int` (exit code)

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_train_cli.py
import json
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import build_spec_from_args, main


def test_build_spec_from_flags(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    argv = [
        "--task", "classification", "--model", "distilbert-base-uncased",
        "--data", str(data_file), "--map", "text=review_text,label=sentiment",
        "--method", "auto", "--epochs", "2", "--out", str(tmp_path / "out"),
    ]
    spec = build_spec_from_args(argv)
    assert spec.task == "classification"
    assert spec.column_map == {"text": "review_text", "label": "sentiment"}
    assert spec.epochs == 2


def test_build_spec_from_config_file(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    config = {
        "task": "classification", "model_id": "distilbert-base-uncased", "method": "auto",
        "data_path": str(data_file), "data_format": "csv", "column_map": {},
        "epochs": 3, "batch": 16, "lr": None, "max_len": 256, "output_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "job.json"
    config_path.write_text(json.dumps(config))
    spec = build_spec_from_args(["--config", str(config_path)])
    assert spec.task == "classification"
    assert spec.epochs == 3


def test_main_returns_nonzero_on_invalid_spec(tmp_path, capsys):
    argv = [
        "--task", "not-a-task", "--model", "m", "--data", str(tmp_path / "missing.csv"),
        "--out", str(tmp_path / "out"),
    ]
    code = main(argv)
    assert code != 0
    assert "unknown task" in capsys.readouterr().err


def test_main_calls_trainer_run_on_valid_spec(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    argv = [
        "--task", "classification", "--model", "m", "--data", str(data_file),
        "--out", str(tmp_path / "out"),
    ]
    with patch("train.run", return_value={"accuracy": 1.0}) as run_mock:
        code = main(argv)
    assert code == 0
    run_mock.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_train_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'train'`

- [ ] **Step 3: Write the implementation**

```python
# train.py
"""CLI: fine-tune any supported task/model/data combination.

Usage:
    python train.py --task classification --model distilbert-base-uncased \
        --data reviews.csv --map text=review_text,label=sentiment --out out/
    python train.py --config configs/my-job.json
"""
import argparse
import json
import sys

from core.job import JobSpec, JobSpecError
from core.trainer import run


def _parse_map(raw: str) -> dict:
    if not raw:
        return {}
    pairs = [p.split("=", 1) for p in raw.split(",")]
    return {k: v for k, v in pairs}


def build_spec_from_args(argv) -> JobSpec:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="path to a saved JobSpec JSON file")
    ap.add_argument("--task")
    ap.add_argument("--model", dest="model_id")
    ap.add_argument("--data", dest="data_path")
    ap.add_argument("--format", dest="data_format", default="csv")
    ap.add_argument("--map", dest="column_map", default="")
    ap.add_argument("--method", default="auto")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-len", dest="max_len", type=int, default=256)
    ap.add_argument("--out", dest="output_dir", default="out/")
    ap.add_argument("--save-config", help="write the resolved JobSpec to this path and exit")
    args = ap.parse_args(argv)

    if args.config:
        with open(args.config) as f:
            spec = JobSpec.from_dict(json.load(f))
    else:
        spec = JobSpec(
            task=args.task,
            model_id=args.model_id,
            method=args.method,
            data_path=args.data_path,
            data_format=args.data_format,
            column_map=_parse_map(args.column_map),
            epochs=args.epochs,
            batch=args.batch,
            lr=args.lr,
            max_len=args.max_len,
            output_dir=args.output_dir,
        )

    if args.save_config:
        with open(args.save_config, "w") as f:
            json.dump(spec.to_dict(), f, indent=2)

    return spec


def main(argv=None) -> int:
    try:
        spec = build_spec_from_args(argv)
        spec.validate()
    except JobSpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    metrics = run(spec)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_train_cli.py -v`
Expected: PASS (all 4 tests)

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_train_cli.py
git commit -m "feat: add generalized train.py CLI (flags or --config)"
```

---

### Task 9: CLI — `predict.py` rewrite

**Files:**
- Modify: `predict.py` (full rewrite in place)
- Test: `tests/test_predict_cli.py`

**Interfaces:**
- Consumes: `core.job.read_manifest`, `core.task_adapters.get_adapter`
- Produces: `main(argv=None) -> int`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_predict_cli.py
import json
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict import main


def test_main_reads_manifest_and_dispatches_to_adapter(tmp_path, capsys):
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"spec": {"task": "classification"}, "status": "completed"}))

    fake_adapter = MagicMock()
    fake_adapter.postprocess_prediction.return_value = [{"label": "pos", "score": 0.9}]
    fake_model = MagicMock(**{"return_value": MagicMock(logits="fake-logits"), "eval.return_value": None})
    fake_adapter.model_class.from_pretrained.return_value = fake_model

    with patch("predict.get_adapter", return_value=fake_adapter), \
         patch("predict.AutoTokenizer") as tok:
        tok.from_pretrained.return_value = MagicMock(return_value={"input_ids": [[1]], "attention_mask": [[1]]})
        code = main(["--model", str(run_dir), "--text", "great service"])

    assert code == 0
    fake_adapter.postprocess_prediction.assert_called_once()
    assert "pos" in capsys.readouterr().out


def test_main_errors_clearly_when_manifest_missing(tmp_path, capsys):
    code = main(["--model", str(tmp_path / "no-such-run"), "--text", "hi"])
    assert code != 0
    assert "manifest" in capsys.readouterr().err.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_predict_cli.py -v`
Expected: FAIL (current `predict.py` has a different `main` shape — no `--task`-free manifest dispatch, different function signatures, no `code`/argv-based `main`)

- [ ] **Step 3: Write the implementation**

```python
# predict.py
"""Run inference with a fine-tuned model directory.

Usage:
    python predict.py --model out/<run_id>/ --text "great service"
"""
import argparse
import sys

from transformers import AutoTokenizer

from core.job import read_manifest
from core.task_adapters import get_adapter


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to a fine-tuned run directory")
    ap.add_argument("--text", required=True, nargs="+", help="one or more texts")
    args = ap.parse_args(argv)

    try:
        manifest = read_manifest(args.model)
    except FileNotFoundError:
        print(f"error: no manifest.json found in {args.model} — is this a completed run directory?", file=sys.stderr)
        return 1

    adapter = get_adapter(manifest["spec"]["task"])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = adapter.model_class.from_pretrained(args.model)
    model.eval()

    encoded = tokenizer(list(args.text), truncation=True, padding=True, return_tensors="pt")
    logits = model(**encoded).logits
    results = adapter.postprocess_prediction(logits)

    for text, result in zip(args.text, results):
        print(f"{result}\t{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_predict_cli.py -v`
Expected: PASS (both tests). Loading via `adapter.model_class.from_pretrained(...)` rather than a hardcoded class means `predict.py` already works correctly for every task type Tasks 10–12 add, with no further changes needed here.

- [ ] **Step 5: Commit**

```bash
git add predict.py tests/test_predict_cli.py
git commit -m "feat: rewrite predict.py to dispatch via run manifest + task adapter"
```

---

### Task 10: Token classification adapter

**Files:**
- Create: `core/task_adapters/token_classification.py`
- Modify: `core/task_adapters/__init__.py` (add import)
- Test: `tests/test_token_classification_adapter.py`

**Interfaces:**
- Consumes: `core.task_adapters.base.TaskAdapter`
- Produces: `TokenClassificationAdapter` registered as `"token_classification"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_token_classification_adapter.py
import os
import sys
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.task_adapters import get_adapter
from core.task_adapters.token_classification import TokenClassificationAdapter


def test_registered_as_token_classification():
    assert isinstance(get_adapter("token_classification"), TokenClassificationAdapter)


def test_required_columns_are_list_valued():
    adapter = TokenClassificationAdapter()
    assert set(adapter.required_columns) == {"tokens", "tags"}


def test_build_dataset_aligns_labels_to_wordpieces():
    adapter = TokenClassificationAdapter()
    tokenizer = MagicMock()
    tokenizer.return_value = MagicMock(
        __getitem__=lambda self, k: {"input_ids": [[101, 1, 2, 102]]}[k],
        word_ids=lambda batch_index=0: [None, 0, 1, None],
    )
    rows = [{"tokens": ["The", "cat"], "tags": ["O", "O"]}]
    ds = adapter.build_dataset(rows, column_map={"tokens": "tokens", "tags": "tags"}, tokenizer=tokenizer)
    assert len(ds) == 1
    assert ds.tag2id == {"O": 0}


def test_compute_metrics_uses_seqeval():
    adapter = TokenClassificationAdapter()
    adapter.id2tag = {0: "O", 1: "B-PER"}
    import numpy as np
    logits = np.array([[[2.0, 0.0], [0.0, 2.0]]])  # 1 example, 2 tokens, 2 classes
    labels = np.array([[0, 1]])
    metrics = adapter.compute_metrics((logits, labels))
    assert "f1" in metrics
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_token_classification_adapter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.task_adapters.token_classification'`

- [ ] **Step 3: Write the implementation**

```python
# core/task_adapters/token_classification.py
"""Token classification: per-token tags (e.g. NER)."""
import numpy as np
import torch
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import AutoModelForTokenClassification

from core.task_adapters.base import TaskAdapter


class _TokenClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, label_ids, tag2id, id2tag):
        self.encodings = encodings
        self.label_ids = label_ids
        self.tag2id = tag2id
        self.id2tag = id2tag

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.label_ids[i])
        return item


class TokenClassificationAdapter(TaskAdapter):
    name = "token_classification"
    model_class = AutoModelForTokenClassification
    required_columns = {"tokens": "list of tokens per row", "tags": "list of tags per row"}

    def build_dataset(self, rows: list, column_map: dict, tokenizer):
        all_tags = sorted({t for r in rows for t in r["tags"]})
        tag2id = {t: i for i, t in enumerate(all_tags)}
        id2tag = {i: t for t, i in tag2id.items()}
        self.tag2id, self.id2tag = tag2id, id2tag

        all_input_ids, all_masks, all_label_ids = [], [], []
        for row in rows:
            encoded = tokenizer(row["tokens"], is_split_into_words=True, truncation=True, padding="max_length", max_length=256)
            word_ids = encoded.word_ids(batch_index=0)
            label_ids = [-100 if w is None else tag2id[row["tags"][w]] for w in word_ids]
            all_input_ids.append(encoded["input_ids"])
            all_masks.append(encoded["attention_mask"])
            all_label_ids.append(label_ids)

        encodings = {"input_ids": all_input_ids, "attention_mask": all_masks}
        return _TokenClassificationDataset(encodings, all_label_ids, tag2id, id2tag)

    def data_collator(self, tokenizer):
        return None

    def compute_metrics(self, eval_pred) -> dict:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_tags, pred_tags = [], []
        for pred_row, label_row in zip(preds, labels):
            true_tags.append([self.id2tag[l] for p, l in zip(pred_row, label_row) if l != -100])
            pred_tags.append([self.id2tag[p] for p, l in zip(pred_row, label_row) if l != -100])
        return {
            "precision": precision_score(true_tags, pred_tags),
            "recall": recall_score(true_tags, pred_tags),
            "f1": f1_score(true_tags, pred_tags),
        }

    def postprocess_prediction(self, raw_output):
        preds = torch.argmax(raw_output, dim=-1)
        return [[self.id2tag[int(p)] for p in row] for row in preds]


from core.task_adapters import register  # noqa: E402

register(TokenClassificationAdapter())
```

- [ ] **Step 4: Register the import and run tests**

Add to `core/task_adapters/__init__.py`:

```python
from core.task_adapters import token_classification  # noqa: E402,F401
```

Add `seqeval>=1.2` to `requirements.txt`.
Run: `pip install -r requirements.txt && pytest tests/test_token_classification_adapter.py -v`
Expected: PASS (all 4 tests)

- [ ] **Step 5: Commit**

```bash
git add core/task_adapters/token_classification.py core/task_adapters/__init__.py tests/test_token_classification_adapter.py requirements.txt
git commit -m "feat: add token classification task adapter (NER-style)"
```

---

### Task 11: Seq2seq adapter

**Files:**
- Create: `core/task_adapters/seq2seq.py`
- Modify: `core/task_adapters/__init__.py` (add import)
- Test: `tests/test_seq2seq_adapter.py`

**Interfaces:**
- Consumes: `core.task_adapters.base.TaskAdapter`
- Produces: `Seq2SeqAdapter` registered as `"seq2seq"`, using `Seq2SeqTrainer`/`Seq2SeqTrainingArguments`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_seq2seq_adapter.py
import os
import sys
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from core.task_adapters import get_adapter
from core.task_adapters.seq2seq import Seq2SeqAdapter


def test_registered_as_seq2seq():
    assert isinstance(get_adapter("seq2seq"), Seq2SeqAdapter)


def test_uses_seq2seq_trainer_and_predict_with_generate():
    adapter = Seq2SeqAdapter()
    assert adapter.trainer_cls is Seq2SeqTrainer
    assert adapter.training_args_cls is Seq2SeqTrainingArguments
    assert adapter.predict_with_generate is True


def test_build_dataset_tokenizes_input_and_target():
    adapter = Seq2SeqAdapter()
    tokenizer = MagicMock()
    tokenizer.side_effect = [
        {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]},
        {"input_ids": [[3, 4]]},
    ]
    rows = [{"input": "summarize: foo", "target": "foo summary"}]
    ds = adapter.build_dataset(rows, column_map={"input": "input", "target": "target"}, tokenizer=tokenizer)
    assert len(ds) == 1


def test_compute_metrics_falls_back_to_loss_only_without_rouge(monkeypatch):
    import core.task_adapters.seq2seq as mod
    monkeypatch.setattr(mod, "_ROUGE_AVAILABLE", False)
    adapter = Seq2SeqAdapter()
    import numpy as np
    metrics = adapter.compute_metrics((np.array([[1]]), np.array([[1]])))
    assert metrics == {}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_seq2seq_adapter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.task_adapters.seq2seq'`

- [ ] **Step 3: Write the implementation**

```python
# core/task_adapters/seq2seq.py
"""Seq2seq: input text -> output text (summarization, translation, ...)."""
import torch
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments

from core.task_adapters.base import TaskAdapter

try:
    from rouge_score import rouge_scorer

    _ROUGE_AVAILABLE = True
except ImportError:
    _ROUGE_AVAILABLE = False


class _Seq2SeqDataset(torch.utils.data.Dataset):
    def __init__(self, input_encodings, target_encodings):
        self.input_encodings = input_encodings
        self.target_encodings = target_encodings

    def __len__(self):
        return len(self.target_encodings["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.input_encodings.items()}
        item["labels"] = torch.tensor(self.target_encodings["input_ids"][i])
        return item


class Seq2SeqAdapter(TaskAdapter):
    name = "seq2seq"
    model_class = AutoModelForSeq2SeqLM
    required_columns = {"input": "source text", "target": "expected output text"}
    trainer_cls = Seq2SeqTrainer
    training_args_cls = Seq2SeqTrainingArguments
    predict_with_generate = True

    def build_dataset(self, rows: list, column_map: dict, tokenizer):
        inputs = [r["input"] for r in rows]
        targets = [r["target"] for r in rows]
        input_enc = tokenizer(inputs, truncation=True, padding=True, max_length=256)
        target_enc = tokenizer(targets, truncation=True, padding=True, max_length=256)
        return _Seq2SeqDataset(input_enc, target_enc)

    def data_collator(self, tokenizer):
        return None

    def compute_metrics(self, eval_pred) -> dict:
        if not _ROUGE_AVAILABLE:
            return {}
        preds, labels = eval_pred
        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(decoded_labels, decoded_preds)]
        return {"rougeL": sum(scores) / len(scores)}

    def postprocess_prediction(self, raw_output):
        return self.tokenizer.batch_decode(raw_output, skip_special_tokens=True)


from core.task_adapters import register  # noqa: E402

register(Seq2SeqAdapter())
```

- [ ] **Step 4: Register the import, add optional dependency, run tests**

Add to `core/task_adapters/__init__.py`:

```python
from core.task_adapters import seq2seq  # noqa: E402,F401
```

Add `rouge_score>=0.1` to `requirements.txt` as an optional line with a comment (`# optional: enables ROUGE for seq2seq eval; falls back to loss-only if absent`).
Run: `pip install -r requirements.txt && pytest tests/test_seq2seq_adapter.py -v`
Expected: PASS (all 4 tests). Note `compute_metrics`/`postprocess_prediction` reference `self.tokenizer`, which isn't set by `__init__` — `core/trainer.py` (Task 7) must assign `adapter.tokenizer = tokenizer` right after loading the tokenizer, before calling `adapter.build_dataset`/constructing the `Trainer`. **Go back and add that one line to `core/trainer.py`'s `run()`** (`adapter.tokenizer = tokenizer`, placed immediately after the `tokenizer = AutoTokenizer.from_pretrained(...)` line), then re-run `pytest tests/test_trainer.py tests/test_seq2seq_adapter.py -v` to confirm both still pass.

- [ ] **Step 5: Commit**

```bash
git add core/task_adapters/seq2seq.py core/task_adapters/__init__.py core/trainer.py tests/test_seq2seq_adapter.py requirements.txt
git commit -m "feat: add seq2seq task adapter (ROUGE-L eval, optional dependency)"
```

---

### Task 12: Causal LM adapter

**Files:**
- Create: `core/task_adapters/causal_lm.py`
- Modify: `core/task_adapters/__init__.py` (add import)
- Test: `tests/test_causal_lm_adapter.py`

**Interfaces:**
- Consumes: `core.task_adapters.base.TaskAdapter`
- Produces: `CausalLMAdapter` registered as `"causal_lm"`, accepting either `prompt`+`completion` columns or a `messages` column (chat format).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_causal_lm_adapter.py
import os
import sys
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.task_adapters import get_adapter
from core.task_adapters.causal_lm import CausalLMAdapter


def test_registered_as_causal_lm():
    assert isinstance(get_adapter("causal_lm"), CausalLMAdapter)


def test_required_columns_accepts_prompt_completion_or_messages():
    adapter = CausalLMAdapter()
    assert "prompt" in adapter.required_columns or "messages" in adapter.required_columns


def test_row_to_text_uses_prompt_completion():
    adapter = CausalLMAdapter()
    text = adapter.row_to_text({"prompt": "Q: 2+2?", "completion": "A: 4"})
    assert "2+2" in text and "4" in text


def test_row_to_text_uses_chat_template_for_messages():
    adapter = CausalLMAdapter()
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "rendered chat"
    adapter.tokenizer = tokenizer
    text = adapter.row_to_text({"messages": [{"role": "user", "content": "hi"}]})
    assert text == "rendered chat"
    tokenizer.apply_chat_template.assert_called_once()


def test_compute_metrics_returns_eval_loss_only():
    adapter = CausalLMAdapter()
    import numpy as np
    metrics = adapter.compute_metrics((np.array([1.0]), np.array([1.0])))
    assert metrics == {}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_causal_lm_adapter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.task_adapters.causal_lm'`

- [ ] **Step 3: Write the implementation**

```python
# core/task_adapters/causal_lm.py
"""Causal LM instruction fine-tuning: prompt+completion or chat messages -> next-token loss."""
import torch
from transformers import AutoModelForCausalLM

from core.task_adapters.base import TaskAdapter


class _CausalLMDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = item["input_ids"].clone()
        return item


class CausalLMAdapter(TaskAdapter):
    name = "causal_lm"
    model_class = AutoModelForCausalLM
    # Either {prompt, completion} or {messages} must be resolvable; data_loader's
    # column-mapping validation only enforces `required_columns` verbatim, so this
    # adapter validates the "either/or" itself in build_dataset (see note in Step 4).
    required_columns = {"prompt": "instruction text", "completion": "expected response text"}

    def row_to_text(self, row: dict) -> str:
        if "messages" in row:
            return self.tokenizer.apply_chat_template(row["messages"], tokenize=False)
        return f"{row['prompt']}\n{row['completion']}"

    def build_dataset(self, rows: list, column_map: dict, tokenizer):
        texts = [self.row_to_text(r) for r in rows]
        encodings = tokenizer(texts, truncation=True, padding=True, max_length=512)
        return _CausalLMDataset(encodings)

    def data_collator(self, tokenizer):
        return None

    def compute_metrics(self, eval_pred) -> dict:
        return {}  # eval loss (perplexity's log) is already reported by Trainer.evaluate()

    def postprocess_prediction(self, raw_output):
        return self.tokenizer.batch_decode(raw_output, skip_special_tokens=True)


from core.task_adapters import register  # noqa: E402

register(CausalLMAdapter())
```

- [ ] **Step 4: Register the import, handle the messages-format case, run tests**

Add to `core/task_adapters/__init__.py`:

```python
from core.task_adapters import causal_lm  # noqa: E402,F401
```

The `messages`-format case needs special handling: `core/data_loader.py`'s `resolve_column_map` only validates one fixed `required_columns` dict, and Task 3 deliberately keeps that contract simple rather than supporting per-adapter alternative column sets generically. Handle the one exception in `core/trainer.py` instead. In `core/trainer.py`, change:

```python
        raw_rows = load_rows(spec.data_path, spec.data_format)
        available_columns = set(raw_rows[0].keys()) if raw_rows else set()
        resolved_map = resolve_column_map(adapter.required_columns, available_columns, spec.column_map)
```

to:

```python
        raw_rows = load_rows(spec.data_path, spec.data_format)
        available_columns = set(raw_rows[0].keys()) if raw_rows else set()
        if spec.task == "causal_lm" and "messages" in available_columns:
            adapter.required_columns = {"messages": "chat messages list"}
        resolved_map = resolve_column_map(adapter.required_columns, available_columns, spec.column_map)
```

Re-run `pytest tests/test_trainer.py -v` to confirm the existing trainer tests (which use `task="classification"` and never hit this branch) still pass.

Run: `pytest tests/test_causal_lm_adapter.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add core/task_adapters/causal_lm.py core/task_adapters/__init__.py core/trainer.py tests/test_causal_lm_adapter.py
git commit -m "feat: add causal LM task adapter (prompt/completion or chat messages)"
```

---

### Task 13: Dashboard job runner (subprocess management)

**Files:**
- Create: `dashboard/__init__.py` (empty)
- Create: `dashboard/runner.py`
- Test: `tests/test_dashboard_runner.py`

**Interfaces:**
- Consumes: `core.job.JobSpec`, `core.job.make_run_id`
- Produces: `start_job(spec: JobSpec) -> str` (run_id), `is_running(run_id: str, output_dir: str) -> bool`, `cancel(run_id: str, output_dir: str) -> bool`, `tail_logs(run_id: str, output_dir: str, from_byte: int = 0) -> tuple[str, int]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_dashboard_runner.py
import os
import sys
import time
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.job import JobSpec
from dashboard.runner import cancel, is_running, start_job, tail_logs


def _spec(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    return JobSpec(
        task="classification", model_id="m", method="auto", data_path=str(data_file),
        data_format="csv", column_map={}, epochs=1, batch=1, lr=None, max_len=16,
        output_dir=str(tmp_path / "out"),
    )


def test_start_job_writes_config_and_spawns_process(tmp_path):
    spec = _spec(tmp_path)
    fake_proc = MagicMock(pid=1234)
    with patch("dashboard.runner.subprocess.Popen", return_value=fake_proc) as popen:
        run_id = start_job(spec)
    assert os.path.exists(os.path.join(spec.output_dir, run_id, "job.json"))
    popen.assert_called_once()
    args = popen.call_args[0][0]
    assert args[0] == sys.executable
    assert "train.py" in args[1]


def test_is_running_true_while_process_tracked(tmp_path):
    spec = _spec(tmp_path)
    fake_proc = MagicMock(pid=1234)
    fake_proc.poll.return_value = None  # still running
    with patch("dashboard.runner.subprocess.Popen", return_value=fake_proc):
        run_id = start_job(spec)
    assert is_running(run_id, spec.output_dir) is True


def test_is_running_false_after_process_exits(tmp_path):
    spec = _spec(tmp_path)
    fake_proc = MagicMock(pid=1234)
    fake_proc.poll.return_value = 0  # exited
    with patch("dashboard.runner.subprocess.Popen", return_value=fake_proc):
        run_id = start_job(spec)
    assert is_running(run_id, spec.output_dir) is False


def test_cancel_kills_tracked_process(tmp_path):
    spec = _spec(tmp_path)
    fake_proc = MagicMock(pid=1234)
    with patch("dashboard.runner.subprocess.Popen", return_value=fake_proc):
        run_id = start_job(spec)
    assert cancel(run_id, spec.output_dir) is True
    fake_proc.kill.assert_called_once()


def test_tail_logs_returns_new_bytes_only(tmp_path):
    spec = _spec(tmp_path)
    fake_proc = MagicMock(pid=1234)
    with patch("dashboard.runner.subprocess.Popen", return_value=fake_proc):
        run_id = start_job(spec)
    log_path = os.path.join(spec.output_dir, run_id, "logs.txt")
    with open(log_path, "w") as f:
        f.write("line1\n")
    text, pos = tail_logs(run_id, spec.output_dir, from_byte=0)
    assert text == "line1\n"
    with open(log_path, "a") as f:
        f.write("line2\n")
    text2, pos2 = tail_logs(run_id, spec.output_dir, from_byte=pos)
    assert text2 == "line2\n"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dashboard_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dashboard.runner'`

- [ ] **Step 3: Write the implementation**

```python
# dashboard/runner.py
"""Spawns and tracks train.py subprocesses for the dashboard server."""
import json
import os
import subprocess
import sys

from core.job import JobSpec, make_run_id

_PROCESSES = {}  # run_id -> subprocess.Popen


def start_job(spec: JobSpec) -> str:
    os.makedirs(spec.output_dir, exist_ok=True)
    run_id = make_run_id(spec)
    run_dir = os.path.join(spec.output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    config_path = os.path.join(run_dir, "job.json")
    with open(config_path, "w") as f:
        json.dump(spec.to_dict(), f, indent=2)

    log_path = os.path.join(run_dir, "logs.txt")
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "train.py", "--config", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    _PROCESSES[run_id] = proc
    return run_id


def is_running(run_id: str, output_dir: str) -> bool:
    proc = _PROCESSES.get(run_id)
    if proc is None:
        return False
    return proc.poll() is None


def cancel(run_id: str, output_dir: str) -> bool:
    proc = _PROCESSES.get(run_id)
    if proc is None:
        return False
    proc.kill()
    return True


def tail_logs(run_id: str, output_dir: str, from_byte: int = 0):
    log_path = os.path.join(output_dir, run_id, "logs.txt")
    with open(log_path) as f:
        f.seek(from_byte)
        text = f.read()
        return text, f.tell()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dashboard_runner.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add dashboard/__init__.py dashboard/runner.py tests/test_dashboard_runner.py
git commit -m "feat: add dashboard job runner (subprocess spawn/track/cancel/logs)"
```

---

### Task 14: Dashboard FastAPI server

**Files:**
- Create: `dashboard/server.py`
- Test: `tests/test_dashboard_server.py`

**Interfaces:**
- Consumes: `dashboard.runner.*`, `core.job.JobSpec`, `core.job.JobSpecError`, `core.job.read_manifest`
- Produces: FastAPI `app` with routes `POST /jobs`, `GET /jobs`, `GET /jobs/{run_id}`, `GET /jobs/{run_id}/logs`, `POST /jobs/{run_id}/cancel`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_dashboard_server.py
import json
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient

from dashboard.server import app

client = TestClient(app)


def test_post_jobs_validates_and_starts(tmp_path):
    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\na,b\n")
    payload = {
        "task": "classification", "model_id": "m", "method": "auto",
        "data_path": str(data_file), "data_format": "csv", "column_map": {},
        "epochs": 1, "batch": 1, "lr": None, "max_len": 16, "output_dir": str(tmp_path / "out"),
    }
    with patch("dashboard.server.start_job", return_value="run123") as start:
        resp = client.post("/jobs", json=payload)
    assert resp.status_code == 200
    assert resp.json() == {"run_id": "run123"}
    start.assert_called_once()


def test_post_jobs_rejects_invalid_spec(tmp_path):
    payload = {
        "task": "not-a-task", "model_id": "m", "method": "auto",
        "data_path": str(tmp_path / "missing.csv"), "data_format": "csv", "column_map": {},
        "epochs": 1, "batch": 1, "lr": None, "max_len": 16, "output_dir": str(tmp_path / "out"),
    }
    resp = client.post("/jobs", json=payload)
    assert resp.status_code == 400
    assert "unknown task" in resp.json()["detail"]


def test_get_jobs_lists_manifests(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    run_dir = out_dir / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({"spec": {"task": "classification"}, "status": "completed"}))
    monkeypatch.setattr("dashboard.server.OUTPUT_DIR", str(out_dir))

    resp = client.get("/jobs")
    assert resp.status_code == 200
    assert resp.json() == [{"run_id": "run1", "status": "completed", "task": "classification"}]


def test_get_job_logs_streams_tail(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    run_dir = out_dir / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "logs.txt").write_text("hello\n")
    monkeypatch.setattr("dashboard.server.OUTPUT_DIR", str(out_dir))

    resp = client.get("/jobs/run1/logs")
    assert resp.status_code == 200
    assert "hello" in resp.text


def test_post_cancel_calls_runner(tmp_path, monkeypatch):
    monkeypatch.setattr("dashboard.server.OUTPUT_DIR", str(tmp_path / "out"))
    with patch("dashboard.server.cancel", return_value=True) as cancel_mock:
        resp = client.post("/jobs/run1/cancel")
    assert resp.status_code == 200
    cancel_mock.assert_called_once_with("run1", str(tmp_path / "out"))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dashboard_server.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dashboard.server'`

- [ ] **Step 3: Write the implementation**

```python
# dashboard/server.py
"""FastAPI dashboard: submit jobs, watch logs, browse run history."""
import glob
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from core.job import JobSpec, JobSpecError, read_manifest
from dashboard.runner import cancel, start_job, tail_logs

OUTPUT_DIR = "out/"

app = FastAPI()


@app.post("/jobs")
def create_job(payload: dict):
    spec = JobSpec.from_dict(payload)
    try:
        spec.validate()
    except JobSpecError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    run_id = start_job(spec)
    return {"run_id": run_id}


@app.get("/jobs")
def list_jobs():
    results = []
    for manifest_path in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*", "manifest.json"))):
        run_id = os.path.basename(os.path.dirname(manifest_path))
        with open(manifest_path) as f:
            manifest = json.load(f)
        results.append({"run_id": run_id, "status": manifest["status"], "task": manifest["spec"]["task"]})
    return results


@app.get("/jobs/{run_id}")
def get_job(run_id: str):
    try:
        return read_manifest(os.path.join(OUTPUT_DIR, run_id))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"no run '{run_id}'")


@app.get("/jobs/{run_id}/logs", response_class=PlainTextResponse)
def get_job_logs(run_id: str):
    text, _ = tail_logs(run_id, OUTPUT_DIR, from_byte=0)
    return text


@app.post("/jobs/{run_id}/cancel")
def cancel_job(run_id: str):
    cancelled = cancel(run_id, OUTPUT_DIR)
    return {"cancelled": cancelled}
```

- [ ] **Step 4: Add dependencies and run tests**

Add `fastapi>=0.111`, `uvicorn>=0.30`, `httpx>=0.27` (needed by `TestClient`) to `requirements.txt`.
Run: `pip install -r requirements.txt && pytest tests/test_dashboard_server.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add dashboard/server.py tests/test_dashboard_server.py requirements.txt
git commit -m "feat: add dashboard FastAPI server (submit/list/logs/cancel)"
```

---

### Task 15: Dashboard static UI

**Files:**
- Create: `dashboard/static/index.html`
- Modify: `dashboard/server.py` (mount static files, serve `index.html` at `/`)

**Interfaces:**
- Consumes: the five endpoints from Task 14, via `fetch()`
- Produces: a single-page vanilla HTML/JS dashboard — no build step, matching the existing repo's `web/index.html` (plain HTML+JS, no bundler).

This task has no new unit-testable Python logic (it's static HTML/JS served by already-tested endpoints), so it's verified manually rather than via pytest — consistent with how `web/index.html` (the existing Vercel demo) has no test file either.

- [ ] **Step 1: Mount the static directory and serve `index.html` at the root**

```python
# dashboard/server.py — add near the top, after `app = FastAPI()`
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app.mount("/static", StaticFiles(directory="dashboard/static"), name="static")


@app.get("/")
def index():
    return FileResponse("dashboard/static/index.html")
```

- [ ] **Step 2: Write the UI**

```html
<!-- dashboard/static/index.html -->
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>transformer-finetune dashboard</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; }
    section { margin-bottom: 2rem; }
    label { display: block; margin-top: 0.75rem; }
    input, select { width: 100%; padding: 0.4rem; }
    button { margin-top: 1rem; padding: 0.5rem 1rem; }
    pre { background: #111; color: #0f0; padding: 1rem; height: 300px; overflow-y: scroll; }
    table { width: 100%; border-collapse: collapse; }
    td, th { border-bottom: 1px solid #ccc; padding: 0.4rem; text-align: left; }
  </style>
</head>
<body>
  <h1>transformer-finetune</h1>

  <section>
    <h2>New job</h2>
    <label>Task
      <select id="task">
        <option value="classification">classification</option>
        <option value="token_classification">token_classification</option>
        <option value="seq2seq">seq2seq</option>
        <option value="causal_lm">causal_lm</option>
      </select>
    </label>
    <label>Model id <input id="model_id" placeholder="distilbert-base-uncased" /></label>
    <label>Data path (CSV/JSONL on this machine) <input id="data_path" placeholder="/path/to/data.csv" /></label>
    <label>Format
      <select id="data_format"><option value="csv">csv</option><option value="jsonl">jsonl</option></select>
    </label>
    <label>Column map (json) <input id="column_map" placeholder='{"text": "review_text"}' /></label>
    <label>Method
      <select id="method"><option value="auto">auto</option><option value="full">full</option><option value="lora">lora</option><option value="qlora">qlora</option></select>
    </label>
    <label>Epochs <input id="epochs" type="number" value="3" /></label>
    <label>Output dir <input id="output_dir" value="out/" /></label>
    <button onclick="submitJob()">Start training</button>
    <p id="submit-error" style="color: red;"></p>
  </section>

  <section>
    <h2>Runs</h2>
    <table id="runs-table"><thead><tr><th>run_id</th><th>task</th><th>status</th></tr></thead><tbody></tbody></table>
  </section>

  <section>
    <h2>Logs</h2>
    <input id="log-run-id" placeholder="run_id to watch" />
    <button onclick="watchLogs()">Watch</button>
    <pre id="log-output"></pre>
  </section>

  <script>
    async function submitJob() {
      document.getElementById('submit-error').textContent = '';
      let columnMap = {};
      const rawMap = document.getElementById('column_map').value.trim();
      if (rawMap) columnMap = JSON.parse(rawMap);

      const payload = {
        task: document.getElementById('task').value,
        model_id: document.getElementById('model_id').value,
        method: document.getElementById('method').value,
        data_path: document.getElementById('data_path').value,
        data_format: document.getElementById('data_format').value,
        column_map: columnMap,
        epochs: parseInt(document.getElementById('epochs').value, 10),
        batch: 16,
        lr: null,
        max_len: 256,
        output_dir: document.getElementById('output_dir').value,
      };
      const resp = await fetch('/jobs', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
      const body = await resp.json();
      if (!resp.ok) {
        document.getElementById('submit-error').textContent = body.detail;
        return;
      }
      document.getElementById('log-run-id').value = body.run_id;
      loadRuns();
      watchLogs();
    }

    async function loadRuns() {
      const resp = await fetch('/jobs');
      const runs = await resp.json();
      const tbody = document.querySelector('#runs-table tbody');
      tbody.innerHTML = '';
      for (const run of runs) {
        const row = document.createElement('tr');
        row.innerHTML = `<td>${run.run_id}</td><td>${run.task}</td><td>${run.status}</td>`;
        tbody.appendChild(row);
      }
    }

    let logInterval = null;
    function watchLogs() {
      if (logInterval) clearInterval(logInterval);
      const runId = document.getElementById('log-run-id').value;
      logInterval = setInterval(async () => {
        const resp = await fetch(`/jobs/${runId}/logs`);
        document.getElementById('log-output').textContent = await resp.text();
      }, 2000);
    }

    loadRuns();
    setInterval(loadRuns, 5000);
  </script>
</body>
</html>
```

- [ ] **Step 3: Manually verify**

Run: `uvicorn dashboard.server:app --reload` and open `http://localhost:8000/` in a browser. Confirm the new-job form renders, `GET /jobs` populates the runs table (empty is fine with no runs yet), and submitting a job with an intentionally-missing data file shows the validation error inline (exercises the `test_post_jobs_rejects_invalid_spec` path end-to-end, through the real browser rather than `TestClient`).

- [ ] **Step 4: Commit**

```bash
git add dashboard/static/index.html dashboard/server.py
git commit -m "feat: add dashboard static UI (new job form, run history, log tail)"
```

---

### Task 16: Migration cleanup — remove old files, update docs and requirements

**Files:**
- Delete: `finetune.py`, `data_utils.py`, `tests/test_data_utils.py`
- Modify: `README.md`
- Modify: `requirements.txt` (final pass — confirm nothing is missing)

**Interfaces:**
- None new — this task removes superseded code and brings documentation in line with the app built in Tasks 1–15.

- [ ] **Step 1: Delete superseded files**

```bash
git rm finetune.py data_utils.py tests/test_data_utils.py
```

- [ ] **Step 2: Run the full test suite to confirm nothing references the deleted files**

Run: `pytest -v`
Expected: PASS for everything except any test explicitly marked slow (Task 17, not written until next); grep for stray references first if anything fails:

Run: `grep -rn "data_utils\|finetune\.py" --include=*.py .`
Expected: no output (aside from this plan/spec docs, which aren't Python)

- [ ] **Step 3: Rewrite `README.md`**

```markdown
# transformer-finetune

Fine-tune any Hugging Face text model — classification, token classification,
seq2seq, or causal LM — on your own CSV/JSONL data, from a CLI or a local web
dashboard. Full fine-tuning or LoRA/QLoRA, chosen automatically from your
model size and hardware (or forced explicitly).

## Quick start

```bash
pip install -r requirements.txt

# CLI
python train.py --task classification --model distilbert-base-uncased \
  --data data/sample.csv --epochs 3 --out out/
python predict.py --model out/<run_id>/ --text "This product is amazing"

# Dashboard
uvicorn dashboard.server:app --reload
# open http://localhost:8000
```

## Task types

| Task | Data columns | Model class |
|---|---|---|
| `classification` | `text`, `label` | `AutoModelForSequenceClassification` |
| `token_classification` | `tokens` (list), `tags` (list) | `AutoModelForTokenClassification` |
| `seq2seq` | `input`, `target` | `AutoModelForSeq2SeqLM` |
| `causal_lm` | `prompt`+`completion`, or `messages` (chat) | `AutoModelForCausalLM` |

Column names in your data don't have to match exactly — pass
`--map logical_name=your_column_name` (comma-separated for multiple).

## Training method

`--method auto` (default) picks the cheapest of full fine-tune / LoRA / QLoRA
that fits your detected GPU (or system RAM on CPU/MPS), in that order. Force
one explicitly with `--method full|lora|qlora`.

## Project layout

```
core/                 # task-agnostic engine: data loading, method selection, job spec, trainer
core/task_adapters/    # one file per task type — the only place task-specific logic lives
train.py, predict.py    # CLI entrypoints
dashboard/                # FastAPI + static UI for submitting jobs and watching runs
out/<run_id>/               # manifest.json, eval.json, model/adapter, logs — one dir per run
tests/                        # no GPU or network download required (one marked-slow exception)
```

## Live demo (Vercel)

Unrelated to the training app above — a separate lightweight text-classification
demo that calls the Hugging Face Inference API, so it deploys without torch:

```bash
vercel --prod        # set HF_TOKEN in the Vercel project settings
```

`api/requirements.txt` keeps the serverless function light; the root
`requirements.txt` is for local training/dashboard use.

## Author

Abbas Mustafa — MSc Cybersecurity @ IMT Atlantique, published NLP research (IEEE FIT 2022), 1st place SOFTEC national ML competition.
Hire me on [Fiverr](https://www.fiverr.com/abbasmsh1) or see [my portfolio](https://github.com/abbasmsh1).
```

- [ ] **Step 4: Sanity-check `requirements.txt` has every dependency introduced across Tasks 1–15**

Expected final contents (order doesn't matter, comments fine):

```
transformers>=4.44
torch>=2.2
scikit-learn>=1.4
numpy>=1.26
accelerate>=0.30
pytest>=8.0
psutil>=5.9
peft>=0.11
seqeval>=1.2
rouge_score>=0.1  # optional: enables ROUGE for seq2seq eval; falls back to loss-only if absent
fastapi>=0.111
uvicorn>=0.30
httpx>=0.27
```

Run: `pip install -r requirements.txt` and confirm it installs cleanly.

- [ ] **Step 5: Commit**

```bash
git add README.md requirements.txt
git commit -m "chore: remove superseded finetune.py/data_utils.py, rewrite README for the generalized app"
```

---

### Task 17: End-to-end slow test

**Files:**
- Create: `tests/test_e2e_slow.py`

**Interfaces:**
- Consumes: `train.py`'s `main`, real `hf-internal-testing/tiny-random-bert` download (network required)

- [ ] **Step 1: Write the test**

```python
# tests/test_e2e_slow.py
"""One real end-to-end run through the full CLI path. Skips itself if there's
no network/model access, so it never blocks the default `pytest` run."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TINY_MODEL = "hf-internal-testing/tiny-random-bert"


def _model_reachable() -> bool:
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(TINY_MODEL)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _model_reachable(), reason="tiny test model not reachable (offline or blocked)")
def test_full_cli_run_trains_one_step(tmp_path):
    from train import main

    data_file = tmp_path / "d.csv"
    data_file.write_text("text,label\ngood,pos\nbad,neg\nokay,pos\nmeh,neg\n")

    argv = [
        "--task", "classification", "--model", TINY_MODEL, "--data", str(data_file),
        "--epochs", "1", "--batch", "2", "--method", "full", "--out", str(tmp_path / "out"),
    ]
    code = main(argv)
    assert code == 0

    run_dirs = os.listdir(tmp_path / "out")
    assert len(run_dirs) == 1
    manifest_path = tmp_path / "out" / run_dirs[0] / "manifest.json"
    assert manifest_path.exists()
```

- [ ] **Step 2: Run it to verify it either passes or self-skips**

Run: `pytest tests/test_e2e_slow.py -v`
Expected: PASS if network access to Hugging Face Hub is available, otherwise SKIPPED with the "not reachable" reason — never FAIL either way in an environment without network.

- [ ] **Step 3: Run the full suite one final time**

Run: `pytest -v`
Expected: PASS for every test in Tasks 1–16, plus this task's test PASS or SKIP.

- [ ] **Step 4: Commit**

```bash
git add tests/test_e2e_slow.py
git commit -m "test: add self-skipping end-to-end CLI training test"
```
