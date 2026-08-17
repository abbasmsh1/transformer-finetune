# transformer-finetune

Fine-tune BERT, RoBERTa, DistilBERT, or T5 on your own text data with one command.

Built as the reference pipeline behind my [Fiverr fine-tuning gig](https://www.fiverr.com/abbasmsh1): you bring a CSV of `text,label` rows, you get back a trained model, an evaluation report, and an inference script.

## Quick start

```bash
pip install -r requirements.txt

# train a classifier
python finetune.py --model distilbert-base-uncased --data data/sample.csv --epochs 3 --out out/

# predict
python predict.py --model out/ --text "This product is amazing"
```

## What it does

- Loads any `text,label` CSV, splits train/validation automatically
- Fine-tunes any Hugging Face encoder model for sequence classification
- Reports accuracy and macro F1 on the held-out split, saved to `out/eval.json`
- Saves model + tokenizer in standard Hugging Face format, loadable anywhere

## Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--model` | `distilbert-base-uncased` | Any HF model id (BERT, RoBERTa, ...) |
| `--data` | required | CSV with `text` and `label` columns |
| `--epochs` | `3` | Training epochs |
| `--batch` | `16` | Batch size |
| `--lr` | `2e-5` | Learning rate |
| `--max-len` | `256` | Max token length |
| `--out` | `out/` | Output directory |

## Live demo (Vercel)

The repo ships a web demo that classifies text through the Hugging Face Inference API, so it deploys to Vercel without torch:

```bash
vercel --prod        # set HF_TOKEN in the Vercel project settings
```

`api/requirements.txt` keeps the serverless function light (fastapi + httpx only); the root `requirements.txt` is for local training. Optional: set `DEMO_TOKEN` to require an `X-Demo-Token` header on the classify endpoint.

## Project layout

```
finetune.py     # training + evaluation CLI
predict.py      # inference CLI
data_utils.py   # CSV loading, label encoding, splitting
data/sample.csv # tiny sentiment demo set
web/index.html  # demo UI
api/index.py    # Vercel serverless demo API (HF Inference)
tests/          # smoke tests (no GPU or download needed)
```

## Author

Abbas Mustafa — MSc Cybersecurity @ IMT Atlantique, published NLP research (IEEE FIT 2022), 1st place SOFTEC national ML competition.
Hire me on [Fiverr](https://www.fiverr.com/abbasmsh1) or see [my portfolio](https://github.com/abbasmsh1).
