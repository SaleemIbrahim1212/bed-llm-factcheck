"""Pydantic schemas for the Class-Stratified BED-LLM Fact-Checking Loop."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

VerdictClass = Literal[
    "Supported",
    "Refuted",
    "Conflicting Evidence/Cherrypicking",
    "Not Enough Evidence",
]

VERDICT_CLASSES: tuple[VerdictClass, ...] = (
    "Supported",
    "Refuted",
    "Conflicting Evidence/Cherrypicking",
    "Not Enough Evidence",
)

AnswerBucket = Literal["A", "B", "C", "D"]
ANSWER_BUCKETS: tuple[AnswerBucket, ...] = ("A", "B", "C", "D")

OPTION_D_TEXT = "Unanswerable / no comparable data found"


class Hypothesis(BaseModel):
    """A concrete, testable world-state hypothesis tied to a verdict class."""

    id: str = Field(..., description="Short unique identifier such as S1, R2, C1, N1.")
    verdict_class: VerdictClass = Field(
        ..., description="AVeriTeC verdict class this hypothesis belongs to."
    )
    description: str = Field(
        ..., description="Concrete, testable description of the hypothesized world state."
    )


class CandidateQuestion(BaseModel):
    """A natural-language investigative question paired with discrete answer buckets."""

    question: str = Field(
        ..., description="Natural-language search/investigative question."
    )
    options: dict[str, str] = Field(
        ...,
        description="Discrete answer buckets A, B, C, and D.",
    )

    @field_validator("options")
    @classmethod
    def validate_options(cls, value: dict[str, str]) -> dict[str, str]:
        normalized = {k.strip().upper(): v.strip() for k, v in value.items()}
        missing = [b for b in ANSWER_BUCKETS if b not in normalized]
        if missing:
            raise ValueError(f"CandidateQuestion options missing keys: {missing}")
        return {b: normalized[b] for b in ANSWER_BUCKETS}


class ScoredCandidate(BaseModel):
    """A candidate question scored under both EIG objectives."""

    candidate: CandidateQuestion
    eig_hypothesis: float = Field(
        ..., description="Hypothesis-level EIG I(Theta; Y | x) in bits."
    )
    eig_class: float = Field(
        ..., description="Class-marginalized EIG I(C; Y | x) in bits."
    )
    likelihood_matrix: list[list[float]] = Field(
        ...,
        description="Matrix of shape (num_hypotheses, 4) giving P(y | theta, x).",
    )


class RetrievedPassage(BaseModel):
    """A single document passage returned by a retriever."""

    doc_id: str
    title: str
    source: str
    text: str
    score: float = 0.0


class MappedAnswer(BaseModel):
    """Structured mapping of a retrieved passage onto answer buckets A/B/C/D (or '-' for free-form)."""

    bucket: Literal["A", "B", "C", "D", "-"]
    bucket_probs: dict[str, float] = Field(
        default_factory=dict,
        description="Normalized probability distribution over A/B/C/D.",
    )
    extracted_answer: str = Field(
        ..., description="Concise factual answer extracted from the passage."
    )
    rationale: str = Field(
        default="", description="Brief justification for the bucket mapping."
    )

    @field_validator("bucket_probs")
    @classmethod
    def validate_bucket_probs(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            return value
        normalized = {k.strip().upper(): float(v) for k, v in value.items()}
        total = sum(max(normalized.get(b, 0.0), 0.0) for b in ANSWER_BUCKETS)
        if total <= 0.0:
            return {b: 0.25 for b in ANSWER_BUCKETS}
        return {b: max(normalized.get(b, 0.0), 0.0) / total for b in ANSWER_BUCKETS}


class FreeFormDecision(BaseModel):
    """Unconstrained LLM step decision for the free-form baseline."""

    action: Literal["ask", "verdict"]
    question: str | None = None
    verdict: VerdictClass | None = None
    confidence: float = 0.0
    rationale: str = ""


class TurnRecord(BaseModel):
    """Complete trace of a single investigative turn."""

    turn: int
    scored_candidates: list[ScoredCandidate] = Field(default_factory=list)
    winning_index: int = 0
    winning_question: CandidateQuestion
    winning_likelihood_matrix: list[list[float]] = Field(default_factory=list)
    retrieved_passage: RetrievedPassage
    mapped_answer: MappedAnswer
    hypothesis_priors_before: list[float] = Field(default_factory=list)
    hypothesis_posteriors_after: list[float] = Field(default_factory=list)
    class_posteriors_before: dict[str, float] = Field(default_factory=dict)
    class_posteriors_after: dict[str, float] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Final output of the fact-checking loop."""

    claim: str
    claim_date: str
    objective: Literal["hypothesis", "class", "baseline", "free"]
    predicted_verdict: VerdictClass
    confidence: float
    stopped_reason: str
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    initial_priors: list[float] = Field(default_factory=list)
    final_hypothesis_posteriors: list[float] = Field(default_factory=list)
    final_class_posteriors: dict[str, float] = Field(default_factory=dict)
    turns: list[TurnRecord]
