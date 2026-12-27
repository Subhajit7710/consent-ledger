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
from general.train import METRICS_PATH as GENERAL_METRICS_PATH
from train import METRICS_PATH

app = FastAPI(title="Over-collection detector (hospital + general)", version=DETECTOR_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

detector = Detector()  # trains either model on first start if its model/ folder is empty


class AnalyzeRequest(BaseModel):
    purpose: str = Field(..., min_length=1, max_length=500, description="Plain-language purpose")
    data_fields: List[str] = Field(..., min_length=1, max_length=32)
    purpose_category: Optional[str] = Field(None, description="Purpose key from /catalog, optionally '<purpose>|<patient_category>'")
    requester_role: Optional[str] = Field(None, description="Requester role key from /catalog")
    patient_category: Optional[str] = Field(None, description="Patient category key from /catalog")
    duration_seconds: Optional[int] = Field(None, gt=0)
    sector: Optional[str] = Field(None, description="'hospital' or 'general'; worked out from the category if omitted")


@app.get("/health")
def health():
    llm = detector.hospital.llm
    ok, note = llm.status() if llm else (False, "not configured")
    return {"status": "ok", "detector_version": DETECTOR_VERSION,
            "llm": {"available": ok, "model": llm.model if llm else None, "note": note}}


@app.get("/catalog")
def get_catalog():
    return catalog()


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    return detector.analyze(
        purpose=request.purpose,
        data_fields=request.data_fields,
        purpose_category=request.purpose_category,
        requester_role=request.requester_role,
        patient_category=request.patient_category,
        duration_seconds=request.duration_seconds,
        sector=request.sector,
    )


@app.get("/metrics")
def metrics():
    return {
        "hospital": json.loads(METRICS_PATH.read_text()),
        "general": json.loads(GENERAL_METRICS_PATH.read_text()),
    }
