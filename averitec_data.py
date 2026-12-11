"""AVeriTeC dataset and per-claim knowledge-store loader.

Works identically on:
  1. The included mock task: `data/mock_averitec/`
  2. Official AVeriTeC files: `dev.json` + `knowledge_store/<claim_id>.json` (JSONL or JSON array)

To plug in a dense retriever (e.g. FAISS + `mixedbread-ai/mxbai-embed-large-v1`),
implement `BaseRetriever` and add a branch inside `build_retriever(...)`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from models import VERDICT_CLASSES, RetrievedPassage, VerdictClass
from retriever import BaseRetriever, BM25ToyRetriever


class AVeriTeCClaim(BaseModel):
    """Normalized representation of a single AVeriTeC claim entry."""

    claim_id: int
    claim: str
    claim_date: str = ""
    label: VerdictClass | None = None
    speaker: str = ""
    reporting_source: str = ""
    original_claim_url: str = ""
    location_iso_code: str = ""
    gold_urls: list[str] = Field(default_factory=list)
    gold_questions: list[str] = Field(default_factory=list)


def _normalize_label(raw: Any) -> VerdictClass | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    for cls in VERDICT_CLASSES:
        if text.lower() == cls.lower():
            return cls
    return None


def load_averitec_claims(
    claims_path: str | Path,
    limit: int | None = None,
) -> list[AVeriTeCClaim]:
    """Load claims from an AVeriTeC JSON file (e.g. `dev.json` or `test.json`)."""
    path = Path(claims_path)
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(raw_items).__name__}.")

    claims: list[AVeriTeCClaim] = []
    for idx, item in enumerate(raw_items):
        claim_id = int(item.get("claim_id", idx))
        gold_urls: list[str] = []
        gold_questions: list[str] = []

        for q_obj in item.get("questions") or []:
            q_text = str(q_obj.get("question", "")).strip()
            if q_text:
                gold_questions.append(q_text)
            for ans in q_obj.get("answers") or []:
                url = str(ans.get("source_url", "") or "").strip()
                if url and url not in gold_urls:
                    gold_urls.append(url)

        claims.append(
            AVeriTeCClaim(
                claim_id=claim_id,
                claim=str(item.get("claim", "")).strip(),
                claim_date=str(item.get("claim_date", "") or "").strip(),
                label=_normalize_label(item.get("label")),
                speaker=str(item.get("speaker", "") or "").strip(),
                reporting_source=str(item.get("reporting_source", "") or "").strip(),
                original_claim_url=str(item.get("original_claim_url", "") or "").strip(),
                location_iso_code=str(item.get("location_ISO_code", "") or "").strip(),
                gold_urls=gold_urls,
                gold_questions=gold_questions,
            )
        )
        if limit is not None and len(claims) >= limit:
            break

    return claims


def _iter_json_or_jsonl(path: Path):
    """Stream either JSONL (official AVeriTeC knowledge stores) or a JSON array."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        first_char = ""
        while True:
            ch = fh.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_char = ch
                break
        fh.seek(0)
        if first_char == "[":
            data = json.load(fh)
            for obj in data:
                if isinstance(obj, dict):
                    yield obj
            return
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def normalize_url(url: str) -> str:
    """Strip Wayback Machine prefix and trailing slashes for fair gold-URL comparison."""
    u = url.strip().lower()
    marker = "web.archive.org/web/"
    if marker in u:
        after = u.split(marker, 1)[1]
        slash = after.find("/")
        if slash != -1:
            u = after[slash + 1 :]
    return u.rstrip("/")


def load_knowledge_store(
    store_path: str | Path,
    claim_id: int | str = 0,
    chunk_sentences: int = 5,
    stride: int = 3,
    max_passages: int | None = None,
    max_chars_per_chunk: int = 1200,
    max_sentences_per_url: int = 120,
) -> list[RetrievedPassage]:
    """Load and chunk a single AVeriTeC per-claim knowledge store (`<claim_id>.json`).

    Each entry in official AVeriTeC knowledge stores has:
        {"url": "...", "url2text": ["sentence 1", ...], "query": "..."}
    Long pages are split into overlapping chunks of `chunk_sentences` sentences.
    """
    path = Path(store_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge store file not found: {path}")

    passages: list[RetrievedPassage] = []

    for doc_idx, rec in enumerate(_iter_json_or_jsonl(path)):
        url = str(rec.get("url", "") or f"doc://{claim_id}/{doc_idx}").strip()
        raw_lines = rec.get("url2text")
        if isinstance(raw_lines, list):
            sentences = [
                str(s).strip()
                for s in raw_lines[:max_sentences_per_url]
                if str(s).strip()
            ]
        elif isinstance(raw_lines, str):
            sentences = [raw_lines.strip()] if raw_lines.strip() else []
        else:
            fallback_text = str(rec.get("text", "") or "").strip()
            sentences = [fallback_text] if fallback_text else []

        if not sentences:
            continue

        title = sentences[0][:120]
        if len(sentences) <= chunk_sentences:
            windows = [sentences]
        else:
            windows = []
            step = max(1, stride)
            for start in range(0, len(sentences), step):
                window = sentences[start : start + chunk_sentences]
                if window:
                    windows.append(window)
                if start + chunk_sentences >= len(sentences):
                    break

        for chunk_idx, window in enumerate(windows):
            chunk_text = " ".join(window)[:max_chars_per_chunk]
            passages.append(
                RetrievedPassage(
                    doc_id=f"{claim_id}-d{doc_idx:03d}-c{chunk_idx:02d}",
                    title=title,
                    source=url,
                    text=chunk_text,
                )
            )
            if max_passages is not None and len(passages) >= max_passages:
                return passages

    return passages


def resolve_knowledge_store_path(data_dir: str | Path, claim_id: int) -> Path:
    """Locate `<claim_id>.json` under standard AVeriTeC folder layouts."""
    root = Path(data_dir)
    candidates = [
        root / "knowledge_store" / f"{claim_id}.json",
        root / "output_dev" / f"{claim_id}.json",
        root / "data_store" / "dev" / f"{claim_id}.json",
        root / "dev_knowledge_store" / f"{claim_id}.json",
        root / f"{claim_id}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def build_retriever(
    passages: list[RetrievedPassage],
    backend: str = "bm25",
    embed_model: str = "mixedbread-ai/mxbai-embed-large-v1",
    cache_dir: str | Path | None = None,
    hybrid_pool: int = 300,
) -> BaseRetriever:
    """Factory for per-claim retrievers (`bm25`, `faiss`, or `hybrid`)."""
    if backend == "bm25":
        return BM25ToyRetriever(corpus=passages)
    if backend == "faiss":
        from dense_retriever import FAISSRetriever

        return FAISSRetriever(
            corpus=passages,
            model_name=embed_model,
            cache_dir=cache_dir,
        )
    if backend == "hybrid":
        from dense_retriever import HybridFAISSRetriever

        return HybridFAISSRetriever(
            corpus=passages,
            model_name=embed_model,
            candidate_pool=hybrid_pool,
        )
    raise ValueError(
        f"Unsupported retriever backend '{backend}'. Supported: 'bm25', 'faiss', 'hybrid'."
    )
