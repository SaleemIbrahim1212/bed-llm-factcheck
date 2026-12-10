"""LLM client wrappers (OpenAI-compatible live client and deterministic mock client)."""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from dotenv import load_dotenv

from models import (
    ANSWER_BUCKETS,
    OPTION_D_TEXT,
    VERDICT_CLASSES,
    CandidateQuestion,
    FreeFormDecision,
    Hypothesis,
    MappedAnswer,
    VerdictClass,
)
from prompts import (
    ANSWER_MAPPER_SYSTEM_PROMPT,
    CANDIDATE_PROPOSER_SYSTEM_PROMPT,
    CLASS_HYPOTHESIS_COUNTS,
    CLASS_ID_PREFIX,
    FREEFORM_EXTRACT_SYSTEM_PROMPT,
    FREEFORM_SYSTEM_PROMPT,
    HYPOTHESIS_SYSTEM_PROMPT,
    LIKELIHOOD_SYSTEM_PROMPT,
    build_answer_mapper_prompt,
    build_candidate_proposer_prompt,
    build_freeform_extract_prompt,
    build_freeform_step_prompt,
    build_hypothesis_prompt,
    build_likelihood_prompt,
)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _softmax_logprobs(
    bucket_logprobs: dict[str, float],
    temperature: float = 1.0,
) -> np.ndarray:
    """Temperature-scaled softmax over ANSWER_BUCKETS (A, B, C, D)."""
    if temperature <= 0.0:
        raise ValueError("logprob temperature must be positive.")
    vals = np.array([bucket_logprobs[b] for b in ANSWER_BUCKETS], dtype=np.float64) / temperature
    shifted = vals - np.max(vals)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class BaseLLMClient(ABC):
    """Common interface for live and mock BED-LLM backends."""

    @abstractmethod
    def generate_hypotheses(self, claim: str, claim_date: str) -> list[Hypothesis]:
        """Generate class-stratified hypotheses across all 4 AVeriTeC verdict classes."""

    @abstractmethod
    def propose_candidates(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        num_candidates: int = 5,
        temperature: float = 1.3,
    ) -> list[CandidateQuestion]:
        """Propose M candidate natural-language questions with A/B/C/D answer buckets."""

    @abstractmethod
    def score_likelihood(
        self,
        hypothesis: Hypothesis,
        candidate: CandidateQuestion,
    ) -> np.ndarray:
        """Return a length-4 probability vector P(y in {A,B,C,D} | theta, x)."""

    def score_likelihood_matrix(
        self,
        hypotheses: list[Hypothesis],
        candidate: CandidateQuestion,
    ) -> np.ndarray:
        """Return the full (len(hypotheses), 4) likelihood matrix for a candidate question."""
        rows = [self.score_likelihood(h, candidate) for h in hypotheses]
        return np.vstack(rows)

    @abstractmethod
    def map_answer(
        self,
        question: str,
        options: dict[str, str],
        passage: str,
    ) -> MappedAnswer:
        """Map a retrieved passage onto answer buckets A/B/C/D + concise extracted answer."""

    @abstractmethod
    def freeform_step(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        turn: int,
        max_turns: int,
        force_verdict: bool = False,
    ) -> FreeFormDecision:
        """Unconstrained baseline step: freely ask a question or output a final verdict."""

    @abstractmethod
    def freeform_extract(self, question: str, passage: str) -> str:
        """Extract a concise factual answer to a free-form question from a passage."""


class OpenAILLMClient(BaseLLMClient):
    """OpenAI-compatible client supporting OpenAI, vLLM, and local Ollama endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        logprob_temperature: float = 1.0,
    ) -> None:
        load_dotenv()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for live mode. "
                "Install it with `pip install openai` or run with `--mock`."
            ) from exc

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.logprob_temperature = logprob_temperature

        # Allow local OpenAI-compatible servers (Ollama/vLLM) with a placeholder key.
        if not resolved_key and resolved_base_url:
            resolved_key = "local-no-key-required"
        if not resolved_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Configure .env (see .env.example) or run with --mock."
            )

        client_kwargs: dict[str, Any] = {"api_key": resolved_key, "timeout": 30.0}
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        self._is_openrouter = bool(
            resolved_base_url and "openrouter.ai" in resolved_base_url.lower()
        )
        # Disable chain-of-thought reasoning tokens on hybrid reasoning models (e.g. Qwen3.5)
        # when extracting single-token logprobs or structured JSON.
        model_lower = self.model.lower()
        self._disable_reasoning = self._is_openrouter and (
            "qwen3.5" in model_lower
            or "qwen3.6" in model_lower
            or "qwen3.7" in model_lower
            or "qwen3.8" in model_lower
            or "qwen4" in model_lower
        )
        self._client = OpenAI(**client_kwargs)

    def _chat_create_with_retry(self, **kwargs: Any) -> Any:
        """Retry transient provider 429/5xx/timeout errors with exponential backoff."""
        delay = 1.5
        for attempt in range(5):
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                name = type(exc).__name__
                is_transient = status in (429, 500, 502, 503, 504) or "Timeout" in name
                if is_transient and attempt < 4:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                raise

    def _generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        extra: dict[str, Any] = {}
        if self._disable_reasoning:
            extra["extra_body"] = {"reasoning": {"enabled": False}}
        try:
            response = self._chat_create_with_retry(
                model=self.model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
                **extra,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in (429, 500, 502, 503, 504):
                raise
            # Some local OpenAI-compatible servers do not accept response_format.
            response = self._chat_create_with_retry(
                model=self.model,
                messages=messages,
                temperature=temperature,
                **extra,
            )

        content = response.choices[0].message.content or "{}"
        return _extract_json_object(content)

    def score_likelihood_matrix(
        self,
        hypotheses: list[Hypothesis],
        candidate: CandidateQuestion,
    ) -> np.ndarray:
        """Evaluate likelihood rows concurrently across hypotheses with gentle concurrency."""
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(hypotheses)))) as pool:
            rows = list(pool.map(lambda h: self.score_likelihood(h, candidate), hypotheses))
        return np.vstack(rows)

    def generate_hypotheses(self, claim: str, claim_date: str) -> list[Hypothesis]:
        hypotheses: list[Hypothesis] = []
        for verdict_class in VERDICT_CLASSES:
            count = CLASS_HYPOTHESIS_COUNTS[verdict_class]
            prefix = CLASS_ID_PREFIX[verdict_class]
            prompt = build_hypothesis_prompt(
                verdict_class=verdict_class,
                claim=claim,
                claim_date=claim_date,
                count=count,
            )
            data = self._generate_json(
                system_prompt=HYPOTHESIS_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.4,
            )
            items = data.get("hypotheses", [])
            if not isinstance(items, list) or len(items) < count:
                raise ValueError(
                    f"Expected {count} hypotheses for class '{verdict_class}', got: {data}"
                )
            for idx, item in enumerate(items[:count], start=1):
                desc = (
                    item["description"].strip()
                    if isinstance(item, dict) and "description" in item
                    else str(item).strip()
                )
                hypotheses.append(
                    Hypothesis(
                        id=f"{prefix}{idx}",
                        verdict_class=verdict_class,
                        description=desc,
                    )
                )
        return hypotheses

    def propose_candidates(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        num_candidates: int = 5,
        temperature: float = 1.3,
    ) -> list[CandidateQuestion]:
        prompt = build_candidate_proposer_prompt(claim, claim_date, qa_history)
        candidates: list[CandidateQuestion] = []
        seen_questions: set[str] = {q.strip().lower() for q, _ in qa_history}

        attempts = 0
        max_attempts = num_candidates * 3
        while len(candidates) < num_candidates and attempts < max_attempts:
            attempts += 1
            try:
                data = self._generate_json(
                    system_prompt=CANDIDATE_PROPOSER_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=temperature,
                )
                question = str(data.get("question", "")).strip()
                raw_options = dict(data.get("options", {}))
                raw_options["D"] = OPTION_D_TEXT
                candidate = CandidateQuestion(question=question, options=raw_options)
            except Exception:
                continue

            norm_q = candidate.question.lower()
            if norm_q in seen_questions and attempts < max_attempts - (
                num_candidates - len(candidates)
            ):
                continue
            seen_questions.add(norm_q)
            candidates.append(candidate)

        if not candidates:
            raise RuntimeError("Failed to generate any valid candidate questions.")
        return candidates

    def score_likelihood(
        self,
        hypothesis: Hypothesis,
        candidate: CandidateQuestion,
    ) -> np.ndarray:
        prompt = build_likelihood_prompt(
            hypothesis_description=hypothesis.description,
            question=candidate.question,
            options=candidate.options,
        )
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": LIKELIHOOD_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
        }
        if self._is_openrouter:
            # Ensure OpenRouter routes to a provider supporting logprobs + top_logprobs.
            extra_body: dict[str, Any] = {"provider": {"require_parameters": True}}
            if self._disable_reasoning:
                extra_body["reasoning"] = {"enabled": False}
            create_kwargs["extra_body"] = extra_body

        response = self._chat_create_with_retry(**create_kwargs)

        choice = response.choices[0]
        token_logprobs: dict[str, float] = {}
        min_seen_lp: float | None = None

        logprobs_obj = getattr(choice, "logprobs", None)
        content_lps = getattr(logprobs_obj, "content", None) if logprobs_obj else None
        if content_lps:
            first_token = content_lps[0]
            top_lps = getattr(first_token, "top_logprobs", None) or []
            for entry in top_lps:
                lp = float(entry.logprob)
                if min_seen_lp is None or lp < min_seen_lp:
                    min_seen_lp = lp
                cleaned = entry.token.strip().upper()
                if cleaned in ANSWER_BUCKETS:
                    if cleaned not in token_logprobs or lp > token_logprobs[cleaned]:
                        token_logprobs[cleaned] = lp

        if token_logprobs:
            floor_lp = (min_seen_lp - 6.0) if min_seen_lp is not None else -15.0
            full_logprobs = {b: token_logprobs.get(b, floor_lp) for b in ANSWER_BUCKETS}
            return _softmax_logprobs(full_logprobs, temperature=self.logprob_temperature)

        # Fallback if an OpenAI-compatible backend omits top_logprobs.
        warnings.warn(
            "Backend did not return token logprobs for A/B/C/D; falling back to peaked token distribution.",
            RuntimeWarning,
            stacklevel=2,
        )
        generated = (choice.message.content or "").strip().upper()[:1]
        if generated in ANSWER_BUCKETS:
            probs = np.array(
                [0.85 if b == generated else 0.05 for b in ANSWER_BUCKETS],
                dtype=np.float64,
            )
            return probs
        return np.full(len(ANSWER_BUCKETS), 0.25, dtype=np.float64)

    def map_answer(
        self,
        question: str,
        options: dict[str, str],
        passage: str,
    ) -> MappedAnswer:
        prompt = build_answer_mapper_prompt(
            question=question,
            options=options,
            passage=passage,
        )
        data = self._generate_json(
            system_prompt=ANSWER_MAPPER_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.0,
        )
        bucket = str(data.get("bucket", "D")).strip().upper()
        if bucket not in ANSWER_BUCKETS:
            bucket = "D"

        raw_probs = data.get("bucket_probs")
        if not isinstance(raw_probs, dict) or not raw_probs:
            raw_probs = {b: (0.88 if b == bucket else 0.04) for b in ANSWER_BUCKETS}

        extracted = str(data.get("extracted_answer", "")).strip() or options[bucket]
        rationale = str(data.get("rationale", "")).strip()
        return MappedAnswer(
            bucket=bucket,  # type: ignore[arg-type]
            bucket_probs=raw_probs,
            extracted_answer=extracted,
            rationale=rationale,
        )

    def _normalize_verdict(self, raw: Any) -> VerdictClass:
        text = str(raw or "").strip().lower()
        for cls in VERDICT_CLASSES:
            if text == cls.lower():
                return cls
        if "conflict" in text or "cherry" in text:
            return "Conflicting Evidence/Cherrypicking"
        if "refut" in text or "false" in text:
            return "Refuted"
        if "support" in text or "true" in text:
            return "Supported"
        return "Not Enough Evidence"

    def freeform_step(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        turn: int,
        max_turns: int,
        force_verdict: bool = False,
    ) -> FreeFormDecision:
        prompt = build_freeform_step_prompt(
            claim=claim,
            claim_date=claim_date,
            qa_history=qa_history,
            turn=turn,
            max_turns=max_turns,
            force_verdict=force_verdict,
        )
        data = self._generate_json(
            system_prompt=FREEFORM_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.7 if not force_verdict else 0.0,
        )
        raw_action = str(data.get("action", "ask")).strip().lower()
        action = "verdict" if (force_verdict or raw_action == "verdict") else "ask"
        question = str(data.get("question", "") or "").strip() or None
        if action == "ask" and not question:
            question = f"What authoritative evidence verifies or refutes: {claim}"
        verdict = self._normalize_verdict(data.get("verdict")) if action == "verdict" else None
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        rationale = str(data.get("rationale", "") or "").strip()
        return FreeFormDecision(
            action=action,  # type: ignore[arg-type]
            question=question,
            verdict=verdict,
            confidence=confidence,
            rationale=rationale,
        )

    def freeform_extract(self, question: str, passage: str) -> str:
        prompt = build_freeform_extract_prompt(question=question, passage=passage)
        data = self._generate_json(
            system_prompt=FREEFORM_EXTRACT_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.0,
        )
        extracted = str(data.get("extracted_answer", "") or "").strip()
        return extracted or passage[:240]


# ---------------------------------------------------------------------------
# Deterministic Mock Backend for Offline Demo & Testing
# ---------------------------------------------------------------------------

_MOCK_HYPOTHESES: list[Hypothesis] = [
    Hypothesis(
        id="S1",
        verdict_class="Supported",
        description=(
            "UN Comtrade and WTO global merchandise trade rankings confirm coffee is the "
            "second most traded physical commodity worldwide by annual export value, immediately behind crude oil."
        ),
    ),
    Hypothesis(
        id="S2",
        verdict_class="Supported",
        description=(
            "Standard global commodity trade benchmarks rank coffee second overall after petroleum "
            "across recent reporting years with no major contradicting authoritative dataset."
        ),
    ),
    Hypothesis(
        id="R1",
        verdict_class="Refuted",
        description=(
            "Wrong rank/value: Authoritative global trade data (UN Comtrade/WTO) shows refined petroleum, "
            "natural gas, gold, iron ore, and copper all vastly exceed coffee's ~$40-50B annual export value, "
            "placing coffee far below #2 globally."
        ),
    ),
    Hypothesis(
        id="R2",
        verdict_class="Refuted",
        description=(
            "Category/benchmark error: Even within non-energy agricultural commodities alone, staples such as "
            "soybeans, wheat, corn, and palm oil exceed or match coffee's global export value."
        ),
    ),
    Hypothesis(
        id="R3",
        verdict_class="Refuted",
        description=(
            "Documented myth/outdated stat: The 'second after oil' line is a widely debunked trade myth "
            "originating from a misquoted 1970s-1990s statistic about developing-country exports."
        ),
    ),
    Hypothesis(
        id="C1",
        verdict_class="Conflicting Evidence/Cherrypicking",
        description=(
            "Narrow historical subset vs. global reality: Coffee genuinely ranked second among legal "
            "commodity exports specifically from developing countries in older 1970s-1990s UNCTAD snapshots, "
            "but total global merchandise trade places many fuels, metals, and crops far ahead of coffee."
        ),
    ),
    Hypothesis(
        id="C2",
        verdict_class="Conflicting Evidence/Cherrypicking",
        description=(
            "Cherry-picked metric vs. standard trade data: Industry summaries sometimes present coffee as #2 "
            "by counting downstream retail value or excluding metals/refined fuels, whereas official global "
            "export statistics rank coffee outside the top 50 commodities."
        ),
    ),
    Hypothesis(
        id="N1",
        verdict_class="Not Enough Evidence",
        description=(
            "Authoritative global commodity trade figures lack standardized international reporting or "
            "comparable dollar valuations across oil, metals, and agricultural goods as of 2026-06-24."
        ),
    ),
]


class _MockQuestionSpec:
    def __init__(
        self,
        key: str,
        candidate: CandidateQuestion,
        likelihood_by_id: dict[str, list[float]],
    ) -> None:
        self.key = key
        self.candidate = candidate
        self.likelihood_by_id = likelihood_by_id


_MOCK_QUESTION_BANK: dict[str, _MockQuestionSpec] = {
    "global_rank": _MockQuestionSpec(
        key="global_rank",
        candidate=CandidateQuestion(
            question=(
                "According to UN Comtrade and WTO global merchandise trade rankings, "
                "where does coffee rank among traded commodities by export value?"
            ),
            options={
                "A": "Coffee ranks 2nd globally right behind crude oil by export value.",
                "B": "Coffee ranks far below 2nd (outside the top 50), behind fuels, metals, and major crops.",
                "C": "Coffee ranks 2nd only in a narrow subset or cherry-picked metric, not total global trade.",
                "D": OPTION_D_TEXT,
            },
        ),
        # Cleanly separates all 4 verdict classes -> highest Class-Marginalized EIG on Turn 1.
        likelihood_by_id={
            "S1": [0.88, 0.04, 0.06, 0.02],
            "S2": [0.84, 0.06, 0.08, 0.02],
            "R1": [0.02, 0.90, 0.06, 0.02],
            "R2": [0.02, 0.86, 0.10, 0.02],
            "R3": [0.02, 0.84, 0.12, 0.02],
            "C1": [0.04, 0.24, 0.70, 0.02],
            "C2": [0.05, 0.26, 0.67, 0.02],
            "N1": [0.03, 0.05, 0.06, 0.86],
        },
    ),
    "discrepancy_mechanism": _MockQuestionSpec(
        key="discrepancy_mechanism",
        candidate=CandidateQuestion(
            question=(
                "Why does coffee's actual international trade standing differ from the "
                "'second after oil' claim across fuels, agricultural commodities, and trade history?"
            ),
            options={
                "A": "Global trade in refined petroleum, natural gas, gold, iron ore, and copper dwarfs coffee.",
                "B": "Agricultural staples like soybeans, wheat, corn, and palm oil surpass coffee even without energy/metals.",
                "C": "The #2 claim traces to a misquoted 1970s-1990s developing-country statistic or cherry-picked metric.",
                "D": OPTION_D_TEXT,
            },
        ),
        # High Hypothesis EIG (splits R1 vs R2 vs R3 cleanly), but LOWER Class-Marginalized EIG
        # because splitting within Refuted cancels out when marginalized by class and S1/S2 collide with N1 on D.
        likelihood_by_id={
            "S1": [0.04, 0.04, 0.05, 0.87],
            "S2": [0.05, 0.05, 0.06, 0.84],
            "R1": [0.92, 0.04, 0.02, 0.02],
            "R2": [0.03, 0.91, 0.04, 0.02],
            "R3": [0.04, 0.03, 0.91, 0.02],
            "C1": [0.04, 0.03, 0.91, 0.02],
            "C2": [0.06, 0.04, 0.88, 0.02],
            "N1": [0.03, 0.03, 0.04, 0.90],
        },
    ),
    "myth_origin": _MockQuestionSpec(
        key="myth_origin",
        candidate=CandidateQuestion(
            question=(
                "Where did the claim that coffee is the second most traded commodity after oil "
                "originate, and is it a misquoted myth or a valid modern narrow trade statistic?"
            ),
            options={
                "A": "It is a documented myth from a misquoted, outdated 1970s-1990s developing-country statistic.",
                "B": "It remains strictly true today under a valid, widely cited narrow commodity definition.",
                "C": "It comes directly from current UN Comtrade global commodity rankings.",
                "D": OPTION_D_TEXT,
            },
        ),
        # Key Turn 2 discriminator between Refuted vs. Conflicting Evidence/Cherrypicking.
        likelihood_by_id={
            "S1": [0.03, 0.06, 0.89, 0.02],
            "S2": [0.04, 0.08, 0.85, 0.03],
            "R1": [0.74, 0.18, 0.04, 0.04],
            "R2": [0.72, 0.20, 0.04, 0.04],
            "R3": [0.91, 0.05, 0.02, 0.02],
            "C1": [0.18, 0.77, 0.03, 0.02],
            "C2": [0.16, 0.79, 0.03, 0.02],
            "N1": [0.05, 0.05, 0.05, 0.85],
        },
    ),
    "export_value": _MockQuestionSpec(
        key="export_value",
        candidate=CandidateQuestion(
            question=(
                "What is the total annual global export value of coffee compared to "
                "crude oil, refined petroleum, and natural gas?"
            ),
            options={
                "A": "Coffee exports are second only to crude oil in annual global dollar value.",
                "B": "Coffee exports are roughly $40-50B/year, dwarfed by trillions in oil and hundreds of billions in gas.",
                "C": "Coffee export values rival oil only when retail coffee-shop sales are counted instead of exports.",
                "D": OPTION_D_TEXT,
            },
        ),
        likelihood_by_id={
            "S1": [0.87, 0.05, 0.05, 0.03],
            "S2": [0.84, 0.06, 0.07, 0.03],
            "R1": [0.02, 0.90, 0.06, 0.02],
            "R2": [0.03, 0.84, 0.10, 0.03],
            "R3": [0.03, 0.82, 0.12, 0.03],
            "C1": [0.04, 0.72, 0.21, 0.03],
            "C2": [0.04, 0.30, 0.63, 0.03],
            "N1": [0.04, 0.06, 0.05, 0.85],
        },
    ),
    "agri_comparison": _MockQuestionSpec(
        key="agri_comparison",
        candidate=CandidateQuestion(
            question=(
                "How does coffee's global export value compare to other agricultural "
                "commodities such as soybeans, wheat, corn, and palm oil?"
            ),
            options={
                "A": "Coffee far outranks every other agricultural commodity in global export value.",
                "B": "Soybeans, wheat, corn, and palm oil exceed or rival coffee's ~$45B global export value.",
                "C": "Coffee ranks #1 among tropical developing-country crops even though bulk grains exceed it globally.",
                "D": OPTION_D_TEXT,
            },
        ),
        likelihood_by_id={
            "S1": [0.85, 0.06, 0.06, 0.03],
            "S2": [0.80, 0.08, 0.09, 0.03],
            "R1": [0.12, 0.74, 0.11, 0.03],
            "R2": [0.02, 0.90, 0.06, 0.02],
            "R3": [0.10, 0.68, 0.19, 0.03],
            "C1": [0.06, 0.28, 0.63, 0.03],
            "C2": [0.08, 0.36, 0.53, 0.03],
            "N1": [0.05, 0.05, 0.05, 0.85],
        },
    ),
    "hs_availability": _MockQuestionSpec(
        key="hs_availability",
        candidate=CandidateQuestion(
            question=(
                "Does UN Comtrade publish standardized, globally comparable HS-code export "
                "value statistics covering coffee, crude oil, and other commodities?"
            ),
            options={
                "A": "Yes, UN Comtrade reports standardized HS-code export values across 190+ countries.",
                "B": "Only partial private estimates exist with incompatible country definitions.",
                "C": "Data is standardized for oil but unavailable for coffee and agricultural goods.",
                "D": OPTION_D_TEXT,
            },
        ),
        likelihood_by_id={
            "S1": [0.90, 0.04, 0.04, 0.02],
            "S2": [0.88, 0.05, 0.05, 0.02],
            "R1": [0.92, 0.03, 0.03, 0.02],
            "R2": [0.90, 0.04, 0.04, 0.02],
            "R3": [0.89, 0.05, 0.04, 0.02],
            "C1": [0.86, 0.07, 0.05, 0.02],
            "C2": [0.85, 0.08, 0.05, 0.02],
            "N1": [0.06, 0.45, 0.24, 0.25],
        },
    ),
    "finland_distractor": _MockQuestionSpec(
        key="finland_distractor",
        candidate=CandidateQuestion(
            question="Which country has the highest coffee consumption per capita in the world?",
            options={
                "A": "Finland leads the world at roughly 12 kg per person per year.",
                "B": "The United States leads the world in per-capita coffee consumption.",
                "C": "Brazil leads the world in per-capita coffee consumption.",
                "D": OPTION_D_TEXT,
            },
        ),
        # Uninformative distractor: identical rows across all hypotheses => EIG == 0.0!
        likelihood_by_id={
            "S1": [0.70, 0.10, 0.10, 0.10],
            "S2": [0.70, 0.10, 0.10, 0.10],
            "R1": [0.70, 0.10, 0.10, 0.10],
            "R2": [0.70, 0.10, 0.10, 0.10],
            "R3": [0.70, 0.10, 0.10, 0.10],
            "C1": [0.70, 0.10, 0.10, 0.10],
            "C2": [0.70, 0.10, 0.10, 0.10],
            "N1": [0.70, 0.10, 0.10, 0.10],
        },
    ),
    "bean_distractor": _MockQuestionSpec(
        key="bean_distractor",
        candidate=CandidateQuestion(
            question="What coffee bean species accounts for the majority of global coffee production?",
            options={
                "A": "Arabica accounts for the majority of global coffee production.",
                "B": "Robusta accounts for over 80% of global coffee production.",
                "C": "Liberica accounts for the majority of global coffee production.",
                "D": OPTION_D_TEXT,
            },
        ),
        # Uninformative distractor => EIG == 0.0!
        likelihood_by_id={
            "S1": [0.64, 0.16, 0.10, 0.10],
            "S2": [0.64, 0.16, 0.10, 0.10],
            "R1": [0.64, 0.16, 0.10, 0.10],
            "R2": [0.64, 0.16, 0.10, 0.10],
            "R3": [0.64, 0.16, 0.10, 0.10],
            "C1": [0.64, 0.16, 0.10, 0.10],
            "C2": [0.64, 0.16, 0.10, 0.10],
            "N1": [0.64, 0.16, 0.10, 0.10],
        },
    ),
}

_MOCK_TURN_POOLS: list[list[str]] = [
    [
        "global_rank",
        "discrepancy_mechanism",
        "export_value",
        "hs_availability",
        "finland_distractor",
    ],
    [
        "myth_origin",
        "export_value",
        "agri_comparison",
        "global_rank",
        "bean_distractor",
    ],
    [
        "agri_comparison",
        "myth_origin",
        "export_value",
        "hs_availability",
        "finland_distractor",
    ],
    [
        "hs_availability",
        "agri_comparison",
        "export_value",
        "myth_origin",
        "bean_distractor",
    ],
]


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM mock for testing and inspecting the BED-LLM loop."""

    def __init__(self) -> None:
        self._question_to_spec: dict[str, _MockQuestionSpec] = {
            spec.candidate.question.strip().lower(): spec
            for spec in _MOCK_QUESTION_BANK.values()
        }

    def generate_hypotheses(self, claim: str, claim_date: str) -> list[Hypothesis]:
        return [h.model_copy() for h in _MOCK_HYPOTHESES]

    def propose_candidates(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        num_candidates: int = 5,
        temperature: float = 1.3,
    ) -> list[CandidateQuestion]:
        asked = {q.strip().lower() for q, _ in qa_history}
        turn_idx = min(len(qa_history), len(_MOCK_TURN_POOLS) - 1)
        ordered_keys = list(_MOCK_TURN_POOLS[turn_idx])
        # Append any remaining unused bank keys as backup so we always return fresh questions.
        for key in _MOCK_QUESTION_BANK:
            if key not in ordered_keys:
                ordered_keys.append(key)

        candidates: list[CandidateQuestion] = []
        for key in ordered_keys:
            cand = _MOCK_QUESTION_BANK[key].candidate
            if cand.question.strip().lower() in asked:
                continue
            candidates.append(cand.model_copy(deep=True))
            if len(candidates) >= num_candidates:
                break
        return candidates

    def score_likelihood(
        self,
        hypothesis: Hypothesis,
        candidate: CandidateQuestion,
    ) -> np.ndarray:
        spec = self._question_to_spec.get(candidate.question.strip().lower())
        if spec is None or hypothesis.id not in spec.likelihood_by_id:
            return np.full(len(ANSWER_BUCKETS), 0.25, dtype=np.float64)
        vec = np.asarray(spec.likelihood_by_id[hypothesis.id], dtype=np.float64)
        return vec / vec.sum()

    def map_answer(
        self,
        question: str,
        options: dict[str, str],
        passage: str,
    ) -> MappedAnswer:
        q_lower = question.strip().lower()
        p_lower = passage.lower()

        # Global trade ranking question
        if "where does coffee rank" in q_lower:
            if "outside the top 50" in p_lower or "iron ore" in p_lower:
                return MappedAnswer(
                    bucket="B",
                    bucket_probs={"A": 0.02, "B": 0.90, "C": 0.06, "D": 0.02},
                    extracted_answer=(
                        "UN Comtrade and WTO data place crude oil, refined petroleum, natural gas, "
                        "gold, iron ore, and copper far above coffee, which sits outside the top 50 globally."
                    ),
                    rationale="Passage directly reports official global rankings placing coffee outside the top 50.",
                )

        # Within-Refuted / discrepancy mechanism question
        if "why does coffee's actual international trade standing differ" in q_lower:
            if "outside the top 50" in p_lower or "iron ore" in p_lower:
                return MappedAnswer(
                    bucket="A",
                    bucket_probs={"A": 0.88, "B": 0.05, "C": 0.05, "D": 0.02},
                    extracted_answer=(
                        "Global trade in refined petroleum, natural gas, gold, iron ore, copper, "
                        "coal, and aluminum dwarfs coffee's export value."
                    ),
                    rationale="Passage cites fuels and metals far outranking coffee in UN Comtrade/WTO rankings.",
                )
            if "soybeans" in p_lower and "wheat" in p_lower:
                return MappedAnswer(
                    bucket="B",
                    bucket_probs={"A": 0.06, "B": 0.88, "C": 0.04, "D": 0.02},
                    extracted_answer=(
                        "Even within agricultural commodities alone, soybeans (~$95B), wheat (>$60B), "
                        "corn (>$55B), and palm oil (~$50B) surpass or match coffee (~$45B)."
                    ),
                    rationale="Passage compares agricultural staples exceeding coffee's export value.",
                )
            if "1970s" in p_lower and "developing countries" in p_lower:
                return MappedAnswer(
                    bucket="C",
                    bucket_probs={"A": 0.05, "B": 0.03, "C": 0.90, "D": 0.02},
                    extracted_answer=(
                        "The claim stems from a misquoted 1970s-1990s UNCTAD statistic about legal "
                        "commodity exports from developing countries rather than total global trade."
                    ),
                    rationale="Passage documents the outdated developing-country origin of the myth.",
                )

        # Myth origin / historical narrow-stat question
        if "where did the claim" in q_lower or "originate" in q_lower:
            if "misquoted" in p_lower and "developing countries" in p_lower:
                return MappedAnswer(
                    bucket="A",
                    bucket_probs={"A": 0.86, "B": 0.10, "C": 0.02, "D": 0.02},
                    extracted_answer=(
                        "Trade economists trace the claim to a misquoted, outdated 1970s-1990s UNCTAD "
                        "statistic about legal commodities exported by developing countries; repeating "
                        "it as a current global ranking is a documented myth."
                    ),
                    rationale="Passage explicitly identifies the claim as a documented myth from an outdated misquoted stat.",
                )

        # Annual dollar export value comparison question
        if "annual global export value" in q_lower and "crude oil" in q_lower:
            if "$40 billion" in p_lower or "1.3 trillion" in p_lower:
                return MappedAnswer(
                    bucket="B",
                    bucket_probs={"A": 0.02, "B": 0.92, "C": 0.04, "D": 0.02},
                    extracted_answer=(
                        "Global coffee exports total roughly $40-50B/year, compared with over $1.3T "
                        "for crude oil, ~$950B for refined petroleum, and >$400B for natural gas."
                    ),
                    rationale="Passage reports exact dollar export figures showing fuels are 10-30x larger than coffee.",
                )

        # Agricultural commodity comparison question
        if "soybeans" in q_lower or "agricultural" in q_lower:
            if "soybeans" in p_lower and "wheat" in p_lower:
                return MappedAnswer(
                    bucket="B",
                    bucket_probs={"A": 0.03, "B": 0.89, "C": 0.06, "D": 0.02},
                    extracted_answer=(
                        "Soybeans (~$95B), wheat (>$60B), corn (>$55B), palm oil (~$50B), and beef/dairy "
                        "exceed or rival coffee's ~$45B global export value."
                    ),
                    rationale="Passage directly compares coffee against major agricultural exports.",
                )

        # HS-code data availability question
        if "hs-code" in q_lower or "standardized" in q_lower:
            if "harmonized system" in p_lower or "190 countries" in p_lower:
                return MappedAnswer(
                    bucket="A",
                    bucket_probs={"A": 0.93, "B": 0.03, "C": 0.02, "D": 0.02},
                    extracted_answer=(
                        "UN Comtrade publishes standardized HS-code annual export values across 190+ "
                        "countries covering coffee (HS 0901), crude oil (HS 2709), and natural gas (HS 2711)."
                    ),
                    rationale="Passage confirms public, standardized global data availability.",
                )

        # Distractor: Finland consumption
        if "consumption per capita" in q_lower and "finland" in p_lower:
            return MappedAnswer(
                bucket="A",
                bucket_probs={"A": 0.92, "B": 0.03, "C": 0.03, "D": 0.02},
                extracted_answer="Finland leads per-capita coffee consumption at roughly 12 kg/person/year.",
                rationale="Passage states Finland leads global per-capita coffee consumption.",
            )

        return MappedAnswer(
            bucket="D",
            bucket_probs={"A": 0.05, "B": 0.05, "C": 0.05, "D": 0.85},
            extracted_answer="No comparable authoritative data found in the retrieved passage.",
            rationale="Retrieved passage did not match any concrete bucket A/B/C.",
        )

    def freeform_step(
        self,
        claim: str,
        claim_date: str,
        qa_history: list[tuple[str, str]],
        turn: int,
        max_turns: int,
        force_verdict: bool = False,
    ) -> FreeFormDecision:
        if force_verdict or len(qa_history) >= 2:
            return FreeFormDecision(
                action="verdict",
                verdict="Refuted",
                confidence=0.90,
                rationale=(
                    "Retrieved trade statistics show many commodities exceed coffee globally, "
                    "and the #2 claim traces to a misquoted older developing-country statistic."
                ),
            )
        mock_free_questions = [
            "Is coffee really the second most traded commodity in the world after oil?",
            "What is the annual export value of coffee compared to crude oil and natural gas?",
        ]
        q = mock_free_questions[min(len(qa_history), len(mock_free_questions) - 1)]
        return FreeFormDecision(
            action="ask",
            question=q,
            rationale="Direct unconstrained search query to check the claim.",
        )

    def freeform_extract(self, question: str, passage: str) -> str:
        # Return first two sentences cleanly for offline mock mode.
        sentences = [s.strip() for s in passage.split(".") if s.strip()]
        return ". ".join(sentences[:2]) + ("." if sentences else "")
