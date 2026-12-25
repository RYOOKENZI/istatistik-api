import os
import re
from pathlib import Path
from typing import Literal

import joblib
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

router = APIRouter(prefix="/api/ade", tags=["ADE-Radar"])

# Dosya yolları ve Hugging Face repo adı (Coolify Environment Variables'dan değiştirilebilir)
BASE_DIR = Path(__file__).resolve().parent.parent
TFIDF_PATH = Path(os.getenv("ADE_TFIDF_PATH", str(BASE_DIR / "models" / "tfidf_lr.joblib")))
BIOBERT_REPO = os.getenv("ADE_BIOBERT_REPO", "KULLANICI_ADIN/ade-biobert-v1")

# RAM önbelleği (uygulama çalıştığı sürece tek sefer yüklenir)
_tfidf_model = None
_biobert_tokenizer = None
_biobert_model = None

# Yaygın tıbbi kısaltmalarda cümleyi yanlış bölmemek için regex
_ABBREV_PATTERN = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Fig|No|vs|etc|al|e\.g|i\.e|mg|ml|kg|yr|mo|wk|hr)\.",
    flags=re.IGNORECASE,
)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=15000)
    model: Literal["biobert", "tfidf_lr"] = "biobert"
    threshold: float = Field(default=0.50, ge=0.05, le=0.95)


class SentenceScore(BaseModel):
    text: str
    score: float


class AnalyzeResponse(BaseModel):
    model: str
    sentences: list[SentenceScore]


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    # Kısaltmalardaki noktaları geçici koru
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    # Ondalık sayıları (örn. 2.5 mg) bölmeden cümle sonlarından ayır
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    # Sunucu RAM güvenliği için tek istekte en fazla 100 cümle
    return sentences[:100]


def get_tfidf_model():
    global _tfidf_model
    if _tfidf_model is None:
        if not TFIDF_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"TF-IDF modeli bulunamadı: {TFIDF_PATH.name}. models/ klasörüne yükleyin.",
            )
        _tfidf_model = joblib.load(TFIDF_PATH)
    return _tfidf_model


def get_biobert_model():
    global _biobert_tokenizer, _biobert_model
    if _biobert_model is None:
        if "KULLANICI_ADIN" in BIOBERT_REPO:
            raise HTTPException(
                status_code=503,
                detail="ADE_BIOBERT_REPO ortam değişkeni ayarlanmamış.",
            )
        try:
            _biobert_tokenizer = AutoTokenizer.from_pretrained(BIOBERT_REPO)
            _biobert_model = AutoModelForSequenceClassification.from_pretrained(BIOBERT_REPO)
            _biobert_model.eval()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"BioBERT Hugging Face'ten yüklenemedi: {exc}",
            )
    return _biobert_tokenizer, _biobert_model


@router.get("/health")
def ade_health():
    return {
        "status": "ok",
        "tfidf_file_exists": TFIDF_PATH.exists(),
        "tfidf_loaded": _tfidf_model is not None,
        "biobert_repo": BIOBERT_REPO,
        "biobert_loaded": _biobert_model is not None,
    }


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_ade(req: AnalyzeRequest):
    sentences = split_sentences(req.text)
    if not sentences:
        return AnalyzeResponse(model=req.model, sentences=[])

    if req.model == "tfidf_lr":
        clf = get_tfidf_model()
        probs = clf.predict_proba(sentences)[:, 1].tolist()
    else:
        tokenizer, model = get_biobert_model()
        probs = []
        batch_size = 16
        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i : i + batch_size]
                enc = tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=128,
                    return_tensors="pt",
                )
                logits = model(**enc).logits
                batch_probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
                probs.extend(batch_probs)

    results = [
        SentenceScore(text=s, score=round(float(p), 4))
        for s, p in zip(sentences, probs)
    ]
    return AnalyzeResponse(model=req.model, sentences=results)
