"""Tests for the modular AVeriTeC data loader, chunker, metrics, and mock evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from averitec_data import (
    build_retriever,
    load_averitec_claims,
    load_knowledge_store,
    resolve_knowledge_store_path,
)
from averitec_eval import compute_metrics, evaluate_single_claim
from llm_client import MockLLMClient
from models import VERDICT_CLASSES

MOCK_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mock_averitec"


def test_load_mock_averitec_claims_covers_all_four_classes() -> None:
    claims = load_averitec_claims(MOCK_DATA_DIR / "dev.json")
    assert len(claims) == 4
    labels = {c.label for c in claims}
    assert labels == set(VERDICT_CLASSES)
    for c in claims:
        assert c.claim
        assert c.claim_date
        assert len(c.gold_urls) >= 1


def test_load_knowledge_store_jsonl_and_chunking(tmp_path: Path) -> None:
    # Verify bundled mock JSONL stores load cleanly.
    ks_path = resolve_knowledge_store_path(MOCK_DATA_DIR, claim_id=0)
    passages = load_knowledge_store(ks_path, claim_id=0)
    assert len(passages) == 6
    assert any("climateaudit.example.org" in p.source for p in passages)

    # Verify overlapping chunking works on long pages and JSON-array format too.
    long_doc = [
        {
            "url": "https://example.org/long",
            "url2text": [f"Sentence {i}." for i in range(1, 10)],
        }
    ]
    arr_path = tmp_path / "99.json"
    arr_path.write_text(json.dumps(long_doc), encoding="utf-8")
    chunks = load_knowledge_store(arr_path, claim_id=99, chunk_sentences=4, stride=2)
    assert len(chunks) == 4
    assert chunks[0].source == "https://example.org/long"
    assert "Sentence 1." in chunks[0].text and "Sentence 4." in chunks[0].text
    assert "Sentence 3." in chunks[1].text


def test_end_to_end_mock_averitec_eval_and_metrics() -> None:
    claims = load_averitec_claims(MOCK_DATA_DIR / "dev.json")
    client = MockLLMClient()

    records = []
    for item in claims:
        ks_path = resolve_knowledge_store_path(MOCK_DATA_DIR, item.claim_id)
        passages = load_knowledge_store(ks_path, claim_id=item.claim_id)
        retriever = build_retriever(passages, backend="bm25")
        rec = evaluate_single_claim(
            item=item,
            method="bed_select",
            client=client,
            retriever=retriever,
            max_turns=1,
            top_k=3,
        )
        records.append(rec)

    metrics = compute_metrics(records)
    assert metrics["n"] == 4
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["gold_url_recall"] == 1.0


def test_faiss_and_hybrid_retrievers_with_mock_encoder(tmp_path: Path) -> None:
    import numpy as np

    from dense_retriever import FAISSRetriever, HybridFAISSRetriever

    class _ToyEncoder:
        """Deterministic 3D keyword encoder for offline FAISS tests."""

        def encode(self, texts: list[str], batch_size=None, max_length=512, is_query=False):
            vecs = []
            for t in texts:
                tl = t.lower()
                v = np.array(
                    [
                        1.0 if ("emission" in tl or "scope" in tl) else 0.05,
                        1.0 if ("tariff" in tl or "wafer" in tl) else 0.05,
                        1.0 if ("rail" in tl or "tunnel" in tl) else 0.05,
                    ],
                    dtype=np.float32,
                )
                v /= np.linalg.norm(v)
                vecs.append(v)
            return np.vstack(vecs)

    ks_path = resolve_knowledge_store_path(MOCK_DATA_DIR, claim_id=0)
    passages = load_knowledge_store(ks_path, claim_id=0)
    enc = _ToyEncoder()

    faiss_ret = FAISSRetriever(passages, encoder=enc, cache_dir=tmp_path)
    hits = faiss_ret.retrieve("Scope 1 2 3 carbon emissions audit", top_k=2)
    assert len(hits) == 2
    assert hits[0].score > 0.9

    # Second instantiation should hit the saved .npy cache cleanly
    faiss_cached = FAISSRetriever(passages, encoder=enc, cache_dir=tmp_path)
    hits2 = faiss_cached.retrieve("Scope 1 2 3 carbon emissions audit", top_k=1)
    assert len(list(tmp_path.glob("emb_*.npy"))) == 1
    assert hits2[0].doc_id in {h.doc_id for h in hits}
    assert abs(hits2[0].score - hits[0].score) < 1e-4

    hybrid_ret = HybridFAISSRetriever(passages, encoder=enc, candidate_pool=4)
    hyb_hits = hybrid_ret.retrieve("NordGrid emissions Scope 1", top_k=2)
    assert len(hyb_hits) == 2
