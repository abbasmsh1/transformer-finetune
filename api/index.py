"""Vercel serverless demo API.

Serves the web UI and proxies classification to the Hugging Face Inference API,
so the demo deploys without torch. Local training uses finetune.py instead.
Set HF_TOKEN in the environment.
"""
import hmac
import os

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="transformer-finetune demo")

_WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "index.html")

ALLOWED_MODELS = {
    "distilbert-base-uncased-finetuned-sst-2-english",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "facebook/bart-large-mnli",
}
ZERO_SHOT_LABELS = ["technology", "sports", "politics", "business", "entertainment"]


class ClassifyRequest(BaseModel):
    text: str
    model: str = "distilbert-base-uncased-finetuned-sst-2-english"


@app.get("/", response_class=HTMLResponse)
def ui():
    with open(_WEB, encoding="utf-8") as f:
        return f.read()


@app.post("/api/classify")
def classify(req: ClassifyRequest, x_demo_token: str | None = Header(default=None)):
    # if DEMO_TOKEN is set, require it - keeps a public demo from burning your HF quota
    required = os.environ.get("DEMO_TOKEN")
    if required and not hmac.compare_digest(x_demo_token or "", required):
        raise HTTPException(401, "missing or wrong X-Demo-Token header")
    if req.model not in ALLOWED_MODELS:
        raise HTTPException(400, "model not in demo allowlist")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise HTTPException(503, "HF_TOKEN not configured on the server")

    payload = {"inputs": req.text[:2000]}
    if req.model == "facebook/bart-large-mnli":
        payload["parameters"] = {"candidate_labels": ZERO_SHOT_LABELS}

    r = httpx.post(
        f"https://api-inference.huggingface.co/models/{req.model}",
        headers={"Authorization": f"Bearer {token}"},
        json=payload,
        timeout=30,
    )
    if r.status_code != 200:
        raise HTTPException(502, f"inference api error {r.status_code}: {r.text[:200]}")
    data = r.json()

    if req.model == "facebook/bart-large-mnli":
        labels = [{"label": l, "score": s} for l, s in zip(data["labels"], data["scores"])]
    else:
        labels = sorted(data[0], key=lambda d: -d["score"])
    return {"labels": labels[:5]}
