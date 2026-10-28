"""Evidence model (PDF 6.3). Every check writes one Check; the dashboard and
explanations are built only from these records."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Band = Literal["approve", "review", "reject_recommended", "insufficient_evidence"]
Kind = Literal["artifact", "consistency", "rule"]


class Span(BaseModel):
    start_s: float
    end_s: float
    score: float


class Check(BaseModel):
    check_id: str
    modality: str
    kind: Kind
    p_synthetic: Optional[float] = None
    quality: float = 1.0
    llr_contribution: float = 0.0
    passed: Optional[bool] = None
    expected: Optional[str] = None
    observed: Optional[str] = None
    artifact_url: Optional[str] = None
    spans: list[Span] = Field(default_factory=list)
    model_version: str = "rules@1"
    detail: dict[str, Any] = Field(default_factory=dict)


class ExplanationLine(BaseModel):
    text: str
    cites: list[str]


class Case(BaseModel):
    case_id: str
    status: str = "completed"
    risk: Optional[int] = None
    band: Band = "insufficient_evidence"
    modalities_used: list[str] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    rules_fired: list[str] = Field(default_factory=list)
    explanation: list[ExplanationLine] = Field(default_factory=list)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    claimed: dict[str, Any] = Field(default_factory=dict)
    worker_errors: dict[str, str] = Field(default_factory=dict)  # modalities that were absent because a worker failed
    created_at: float = 0.0
    capture: str = "upload"   # "live": the video came from the dashboard's live recorder

    def check(self, check_id: str) -> Optional[Check]:
        return next((c for c in self.checks if c.check_id == check_id), None)
