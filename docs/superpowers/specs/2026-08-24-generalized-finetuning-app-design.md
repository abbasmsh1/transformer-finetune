# Generalized fine-tuning app — design

## Goal

Generalize `transformer-finetune` from a fixed BERT-family/sequence-classification/CSV
pipeline into a local app that fine-tunes **any Hugging Face text model, on any of the
common task types, given arbitrary tabular data** — via a CLI and a local web dashboard,
both driven by the same job spec.

## Scope

**In scope:**
- Task types: sequence classification, token classification, seq2seq, causal LM (incl.
  chat/instruction data via the tokenizer's chat template).
- Training methods: full fine-tune, LoRA, QLoRA — auto-selected from detected hardware
  and model size, always overridable.
- Data: local CSV/JSONL files, flexible column mapping per task.
- Interfaces: generalized CLI (`train.py`/`predict.py`) and a local FastAPI + static web
  dashboard for job submission, live logs, and run history.
- Compute: local/self-hosted only (the machine running the app, one GPU/CPU/MPS device).

**Out of scope (explicitly):**
- Cloud/managed GPU backends (Modal, RunPod, SageMaker, etc.) — local only for now.
- Non-text modalities (vision, audio).
- Multi-GPU / distributed training.
- Hosted multi-user deployment, auth, or experiment-tracking integrations (W&B etc.).
- The existing `api/` + `web/` Vercel demo (HF Inference API text classifier) — left
  completely untouched; it is unrelated to this app.

## Architecture

A single **job spec** (JSON) is the contract every piece talks through:

```json
{
  "task": "classification",
  "model_id": "distilbert-base-uncased",
  "method": "auto",
  "data": {
    "path": "reviews.csv",
    "format": "csv",
    "column_map": {"text": "review_text", "label": "sentiment"}
  },
  "hyperparams": {"epochs": 3, "batch": 16, "lr": null, "max_len": 256},
  "output_dir": "out/"
}
```

The CLI and the dashboard both just build and submit this spec — nothing downstream
cares which one produced it.

```
transformer-finetune/
  core/
    task_adapters/         # classification.py, token_classification.py, seq2seq.py, causal_lm.py, registry.py
    data_loader.py          # CSV/JSONL loading + column mapping (generalizes data_utils.py)
    device_probe.py         # detect cuda/mps/cpu + available memory
    method_select.py        # full vs LoRA vs QLoRA decision (device + model size aware)
    job.py                   # JobSpec dataclass, .validate(), manifest read/write
    trainer.py                # builds + runs the HF Trainer/Seq2SeqTrainer for a job spec
  train.py                  # CLI entrypoint (flags or --config)
  predict.py                 # CLI entrypoint (reads manifest, task-adapter aware)
  dashboard/
    server.py                # FastAPI app (see API section)
    static/                  # new-job form, job detail/logs, run history pages
  api/, web/                 # UNCHANGED — existing Vercel HF-Inference demo
  configs/                   # example/saved job specs
  out/<run_id>/              # manifest.json, eval.json, progress.json, model or adapter, logs.txt
  tests/
```

Training always runs as a **subprocess** (`python train.py --config <spec>.json`),
whether launched directly from the CLI or spawned by the dashboard server: it's
long-running and blocking, so the subprocess boundary gives cancellation (kill it) and
log streaming (pipe stdout) for free, and keeps the dashboard server itself simple and
never blocked.

## Task adapters

Every task type implements the same interface, so `train.py`/`predict.py` never branch
on task type themselves:

```python
class TaskAdapter(Protocol):
    required_columns: dict[str, str]   # logical name -> hint
    def load_model(model_id: str, method: str, **kw) -> PreTrainedModel: ...
    def build_dataset(rows: list[dict], column_map: dict, tokenizer) -> Dataset: ...
    def data_collator(tokenizer) -> Callable: ...
    def compute_metrics(eval_pred) -> dict: ...
    def postprocess_prediction(raw_output) -> Any: ...
```

| Adapter | HF model class | Required columns | Metrics |
|---|---|---|---|
| `classification` | `AutoModelForSequenceClassification` | `text`, `label` | accuracy, macro F1 |
| `token_classification` | `AutoModelForTokenClassification` | `tokens` (list/row), `tags` (list/row) | seqeval precision/recall/F1 |
| `seq2seq` | `AutoModelForSeq2SeqLM` | `input`, `target` | ROUGE-L (loss-only if `rouge_score` missing) |
| `causal_lm` | `AutoModelForCausalLM` | `prompt`+`completion` **or** `messages` (chat template) | eval loss / perplexity |

`load_model` is where LoRA/QLoRA wrapping happens (via `method_select.py` +
`peft.get_peft_model`), so adding a 5th task type later means writing one adapter file
and registering it — nothing else changes.

## Data loading & column mapping

`core/data_loader.py`:

1. **Sniff format** from extension (`.csv` / `.jsonl`) and read raw rows as
   `list[dict]` (CSV via `csv.DictReader`, JSONL via one `json.loads` per line).
2. **Resolve column map**: if a task's required logical column name exists verbatim in
   the data, it's used by default; otherwise the caller (CLI flag or dashboard form)
   must supply `logical_name=actual_column_name` pairs.
3. **Validate** against the adapter's `required_columns` before training starts —
   missing/misnamed columns fail immediately with a message naming exactly what's
   missing. For `causal_lm`'s `messages` format, each row is validated as a list of
   `{role, content}` dicts.
4. **Drop malformed/empty rows silently** (matches today's `load_csv` behavior), but log
   `"dropped N of M rows (missing required field)"` so it isn't invisible.
5. **Split**: today's shuffled, seeded 80/20 `train_val_split` stays the default for all
   task types; list-valued columns (`token_classification`) split the same way, indexing
   rows not characters.

The dashboard's column-mapping form is generated from `required_columns`; for
`token_classification` it additionally hints "this column must contain a list per row."

## Method selection (device + model size aware)

`core/device_probe.py` detects, at startup:
- **CUDA**: `torch.cuda.is_available()` → per-GPU VRAM via
  `torch.cuda.get_device_properties(i).total_memory`.
- **MPS**: `torch.backends.mps.is_available()` → no VRAM query exists, so system RAM
  (`psutil.virtual_memory().available`) is used as the budget proxy.
- **CPU**: same RAM-based budget; flagged so QLoRA (`bitsandbytes` + CUDA) is never
  attempted.

`core/method_select.py`, given `model_id` and `method` (`auto|full|lora|qlora`):

- Cost heuristic (documented as approximate, bytes/param, AdamW-based):
  **full ≈16, LoRA ≈3, QLoRA ≈1**.
- `auto` tries, in order, full → LoRA → QLoRA, and takes the first whose estimated
  footprint fits under 80% of the detected budget. If none fit, it fails *before*
  downloading the model: `"model needs ~X GB, only Y GB available on <device> — try a
  smaller model or free up memory"`.
- An explicit `qlora` request on CPU/MPS auto-downgrades to `lora` with a logged
  warning (device makes QLoRA impossible, not a preference); if `lora` doesn't fit
  either, it fails with the same sizing message rather than OOM-crashing mid-run.
- LoRA/QLoRA wrap via `peft.get_peft_model(model, LoraConfig(target_modules=None, ...))`
  — `target_modules=None` uses peft's built-in per-architecture defaults; for an
  unrecognized architecture, fall back to regex-matching all `nn.Linear` module names.
- Method-appropriate hyperparameter defaults (e.g. LR `2e-4` for LoRA vs `2e-5` for
  full) are still overridable via explicit flags/config.

## CLI & job config

```bash
# flags (generalizes today's interface)
python train.py --task classification --model distilbert-base-uncased \
  --data reviews.csv --map text=review_text,label=sentiment \
  --method auto --epochs 3 --out out/

# or a saved config
python train.py --config configs/my-classifier.json
```

`core/job.py` defines `JobSpec` with `.validate()` — checks task type is known, method
is legal for the detected device, and the data file/format exist — run *before* any
model or data loading, so the CLI and dashboard share identical, immediate error
messages. `--save-config` dumps whatever the flags resolved to as JSON for reuse.

Each run writes `out/<run_id>/manifest.json`: the resolved `JobSpec`, start/end time,
git commit (if available), and final metrics — `out/` is self-documenting. `run_id` is
a timestamp + short config hash, so re-running an identical config doesn't clobber the
previous run.

`predict.py` reads the run's manifest to know which task adapter and postprocessing to
use, so it never needs a `--task` flag itself:

```bash
python predict.py --model out/<run_id>/ --text "great service"
```

## Dashboard (FastAPI + static UI)

Endpoints (`dashboard/server.py`):
- `POST /jobs` — accepts a job spec, validates it, spawns the training subprocess.
- `GET /jobs` — lists runs by reading `out/*/manifest.json`.
- `GET /jobs/{run_id}` — full manifest + live status.
- `GET /jobs/{run_id}/logs` — SSE stream tailing the subprocess's stdout.
- `POST /jobs/{run_id}/cancel` — kills the subprocess.

Pages (`dashboard/static/`):
- **New job**: pick a local file → preview first 5 rows → pick task/model/method →
  column-mapping form (generated from the adapter's `required_columns`) → submit.
- **Job detail**: live log tail + a progress bar driven by `progress.json`
  (step/epoch/loss), which `core/trainer.py` rewrites every `logging_steps`.
- **History**: list of past runs with status and final metrics.

## Error handling

- `JobSpec.validate()` and the device/memory pre-flight both run before any download —
  bad config or an infeasible method fails in milliseconds.
- A subprocess exiting non-zero sets the manifest's `status: "failed"` plus its last 20
  log lines, so a run never hangs in "running" state forever.
- Malformed data rows are dropped with a logged count (see Data loading, point 4).

## Testing

Keeps the existing "no GPU, no download needed" philosophy for the default suite:
- `JobSpec.validate()` — valid/invalid specs, per branch.
- `data_loader` — column mapping, row-dropping counts, both CSV and JSONL, all four
  adapters' required-column shapes (including `token_classification`'s list columns).
- `method_select` — every `auto` branch (full/LoRA/QLoRA fits, none fit) driven by a
  **fake** probed device (no real hardware needed), plus the CPU/MPS QLoRA-downgrade
  path.
- Task-adapter registry — structural conformance to `TaskAdapter`, not actual training.
- Dashboard endpoints via FastAPI `TestClient`, with the subprocess runner stubbed out.

One real, marked-slow end-to-end test trains `hf-internal-testing/tiny-random-bert` for
1 step on a 4-row fixture CSV, skipped automatically if torch/network aren't available —
validates the full path exists without being part of a normal fast test run.

## Migration

- `finetune.py`, `data_utils.py` are replaced by `core/` + `train.py` (best done as a
  rename/refactor, not a parallel copy, so there's one path forward).
- `predict.py` keeps its name and basic shape, gains manifest-driven task-adapter
  dispatch.
- `tests/` updates to the new module paths; the "no GPU/download for the default suite"
  rule carries forward unchanged.
- README rewritten for the generalized CLI + dashboard; `api/`/`web/` section stays as
  written today, unchanged.
