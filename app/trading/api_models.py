"""Request models for the trading control-plane API.

Pydantic models are the request contract: unknown fields are rejected
(``extra="forbid"``) so a caller cannot smuggle unvalidated context past the
documented surface, and every numeric field carries its documented bound.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contract import CONTRACT_ID


class CandlePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: float
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(default=0.0, ge=0)


class MarketContextPayload(BaseModel):
    """Verified market evidence supplied by the Core producer."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=64)
    timeframe: str = Field(default="5m", max_length=8)
    candles: list[CandlePayload] = Field(default_factory=list, max_length=2000)
    atr: float | None = Field(default=None, ge=0)
    regime: str = Field(default="unknown", max_length=40)
    trend: str = Field(default="neutral", max_length=40)
    momentum: str = Field(default="neutral", max_length=40)
    volatility: str = Field(default="unknown", max_length=40)
    confidence: float = Field(default=0.5, ge=0, le=1)
    thesis: str = Field(default="", max_length=1000)


class ReasoningProposalRequest(BaseModel):
    """One request for model reasoning about an already-assessed market."""

    model_config = ConfigDict(extra="forbid")

    contract: str = Field(default=CONTRACT_ID, max_length=120)
    decision_id: str = Field(min_length=1, max_length=200)
    correlation_id: str = Field(default="", max_length=200)
    symbol: str = Field(min_length=1, max_length=64)
    side: Literal["buy", "sell"]
    entry_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    confidence: float = Field(default=0.5, ge=0, le=1)
    rationale: str = Field(default="", max_length=1000)
    input_evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    market: MarketContextPayload
    # Originating GGUF validation identity, when the caller has one. Cloud
    # echoes it verbatim and never mints one: a fabricated id would claim
    # provenance (a validation record) that never existed. An advisory stage
    # with no validation record sends nothing and the document carries "".
    validation_id: str = Field(default="", max_length=128)
