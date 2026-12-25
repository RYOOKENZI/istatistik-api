import os
import re
from pathlib import Path

import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/ade", tags=["ADE-Radar"])

BASE_DIR = Path(__file__).resolve().parent.parent
TFIDF_PATH = Path(os.getenv("ADE_TFIDF_PATH", str(BASE_DIR / "models" / "tfidf_lr.joblib")))

_tfidf_model = None

_ABBREV_PATTERN = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Fig|No|vs|etc|al|e\.g|i\.e|mg|ml|kg|yr|mo|wk|hr)\.",
    flags=re.IGNORECASE,
)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=15000)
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
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return sentences[:100]


def get_tfidf_model():
    global _tfidf_model
    if _tfidf_model is None:
        if not TFIDF_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model bulunamadı: {TFIDF_PATH.name}. models/ klasörüne ekleyin.",
            )
        _tfidf_model = joblib.load(TFIDF_PATH)
    return _tfidf_model


@router.get("/health")
def ade_health():
    return {
        "status": "ok",
        "model": "tfidf_lr",
        "tfidf_file_exists": TFIDF_PATH.exists(),
        "tfidf_loaded": _tfidf_model is not None,
    }


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_ade(req: AnalyzeRequest):
    sentences = split_sentences(req.text)
    if not sentences:
        return AnalyzeResponse(model="tfidf_lr", sentences=[])

    clf = get_tfidf_model()
    probs = clf.predict_proba(sentences)[:, 1].tolist()

    results = [
        SentenceScore(text=s, score=round(float(p), 4))
        for s, p in zip(sentences, probs)
    ]
    return AnalyzeResponse(model="tfidf_lr", sentences=results)
