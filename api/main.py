"""FastAPI offer endpoint."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from uplift import __version__

app = FastAPI(title="Discount uplift offer API", version=__version__)


class OfferRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)


class OfferResponse(BaseModel):
    chosen_offer: str
    uplift_per_arm: dict[str, float]
    expected_incremental_revenue_eur: float
    model_version: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "ts": datetime.now(UTC).isoformat()}


@app.get("/model-info")
def model_info() -> dict[str, str]:
    return {
        "model_version": "untrained-stub",
        "package_version": __version__,
        "status": "scaffold",
    }


@app.post("/offer", response_model=OfferResponse)
def offer(payload: OfferRequest) -> OfferResponse:
    # Placeholder until the champion artefact is loaded.
    _ = payload.features
    return OfferResponse(
        chosen_offer="no_offer",
        uplift_per_arm={
            "reminder_only": 0.0,
            "discount_20": 0.0,
            "discount_40": 0.0,
        },
        expected_incremental_revenue_eur=0.0,
        model_version="untrained-stub",
    )
