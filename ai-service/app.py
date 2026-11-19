"""FastAPI wrapper around the over-collection detector.

    uvicorn app:app --port 8000

    GET  /health    service status
    GET  /catalog   data-field taxonomy and purpose categories (used to build forms)
    POST /analyze   assess one consent request
    GET  /metrics   evaluation results from the last training run
"""
import json
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from detector import DETECTOR_VERSION, Detector, catalog
from train import METRICS_PATH

app = FastAPI(title="Over-collection detector", version=DETECTOR_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

detector = Detector()  # trains the model on first start if model/ is empty


class AnalyzeRequest(BaseModel):
    purpose: str = Field(..., min_length=1, max_length=500, description="Plain-language purpose")
    data_fields: List[str] = Field(..., min_length=1, max_length=32)
    purpose_category: Optional[str] = Field(None, description="Category key from /catalog, if declared")
    duration_seconds: Optional[int] = Field(None, gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "detector_version": DETECTOR_VERSION}


@app.get("/catalog")
def get_catalog():
    return catalog()


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    return detector.analyze(
        purpose=request.purpose,
        data_fields=request.data_fields,
        purpose_category=request.purpose_category,
        duration_seconds=request.duration_seconds,
    )


@app.get("/metrics")
def metrics():
    return json.loads(METRICS_PATH.read_text())
