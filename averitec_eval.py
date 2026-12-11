"""Modular AVeriTeC Evaluation Harness (BED-Select + Shared Full-Text Judge vs. Baselines).

Designed to run out-of-the-box on `data/mock_averitec/` (both `--mock` and live) and
drop directly onto official AVeriTeC `dev.json` + per-claim knowledge stores via `--data-dir`.

Methods compared (all share the EXACT SAME retriever and EXACT SAME full-text LLM judge):
  1. `bed_select`:       Class-Stratified EIG I(C; Y | x) picks the winning question -> retrieve -> judge
  2. `class_aware_free`: Single 4-class-framed free question (no EIG) -> retrieve -> judge
  3. `free`:             Unconstrained free-form question (no EIG, no 4-class framing) -> retrieve -> judge
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from averitec_data import (
    AVeriTeCClaim,
    build_retriever,
    load_averitec_claims,
    load_knowledge_store,
    normalize_url,
    resolve_knowledge_store_path,
)
from bed_math import (
    apply_oracle_noise,
    compute_eig_class_marginalized,
    compute_eig_hypothesis,
    normalize_class_priors,
)
from fetch_averitec_dev import RemoteKnowledgeStoreClient
from llm_client import BaseLLMClient, MockLLMClient, OpenAILLMClient
from models import VERDICT_CLASSES, RetrievedPassage, VerdictClass
from prompts import format_qa_history
from retriever import BaseRetriever

EvalMethod = Literal["bed_select", "class_aware_free", "free", "parallel_multi_query"]

# ---------------------------------------------------------------------------
# Prompts shared across evaluation methods
# ---------------------------------------------------------------------------

CLASS_AWARE_FREE_SYSTEM = (
    "You are an expert AVeriTeC fact-checker proposing one targeted, non-redundant search question. "
    "Return strictly valid JSON."
)

CLASS_AWARE_FREE_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}
Speaker / Source: {metadata}

Evidence Gathered So Far:
{qa_history_block}

Before choosing your next search question, consider all 4 possible AVeriTeC outcomes:
1. Supported (holds under standard definitions with no major counter-evidence)
2. Refuted (wrong value, failed proposal, or debunked statement)
3. Conflicting Evidence/Cherrypicking (true only under a narrow scope/subset, contradicted by broader standard metrics)
4. Not Enough Evidence (authoritative data unreleased, blinded, or incomparable as of {claim_date})

Propose ONE standalone natural-language search question that best tests the most important unresolved angle without repeating earlier questions.

Return strictly valid JSON:
{{
  "question": "...",
  "rationale": "..."
}}
"""

FULL_TEXT_JUDGE_SYSTEM = (
    "You are an impartial AVeriTeC fact-checking judge. Evaluate the claim STRICTLY from the "
    "retrieved evidence passages below. Do not rely on unverified assumptions. Return strictly valid JSON."
)

PARALLEL_MULTI_QUERY_SYSTEM = (
    "You are an expert investigative fact-checker generating 3 distinct, non-redundant search "
    "questions in a single pass to cover all verification angles. Return strictly valid JSON."
)

PARALLEL_MULTI_QUERY_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}
Speaker / Source: {metadata}

Generate exactly {num_queries} distinct, standalone natural-language search questions that together cover all key verification angles:
1. Direct empirical / authoritative check of the core factual claim and numbers.
2. Counter-evidence, broader context, or cherry-picking / scope check.
3. Official source, date, or data-availability verification as of {claim_date}.

Return strictly valid JSON:
{{
  "questions": [
    "Question 1...",
    "Question 2...",
    "Question 3..."
  ]
}}
"""

FULL_TEXT_JUDGE_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}
Speaker / Source: {metadata}

Retrieved Q&A Evidence Trace:
{evidence_block}

Assign the single best AVeriTeC verdict label based STRICTLY on the retrieved evidence:
- "Supported": Directly confirmed under standard definitions with no major counter-evidence.
- "Refuted": Directly contradicted (wrong value, failed proposal, or documented myth).
- "Conflicting Evidence/Cherrypicking": True only in a narrow/older scope or cherry-picked subset, while broader standard data contradicts the unqualified claim.
- "Not Enough Evidence": Authoritative data is missing, blinded, unreleased, or insufficient as of {claim_date}.

Return strictly valid JSON:
{{
  "verdict": "Supported" | "Refuted" | "Conflicting Evidence/Cherrypicking" | "Not Enough Evidence",
  "confidence": 0.0,
  "rationale": "1-2 sentence explanation grounded strictly in the retrieved passages."
}}
"""


# ---------------------------------------------------------------------------
# Helpers: Evidence formatting, LLM wrappers, and mock-mode support
# ---------------------------------------------------------------------------


def _format_metadata(item: AVeriTeCClaim) -> str:
    parts = [p for p in (item.speaker, item.reporting_source, item.location_iso_code) if p]
    return " | ".join(parts) if parts else "Unknown"


def _format_passages(passages: list[RetrievedPassage]) -> str:
    return "\n".join(
        f"- [{p.doc_id} | {p.source} | score={p.score:.2f}] {p.text}"
        for p in passages
    )


def _format_evidence_trace(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(No evidence retrieved.)"
    blocks = []
    for t in turns:
        blocks.append(
            f"Turn {t['turn']} Question: {t['question']}\n"
            f"Retrieved Passages:\n{t['passages_text']}"
        )
    return "\n\n".join(blocks)


def _propose_class_aware_free_question(
    client: BaseLLMClient,
    item: AVeriTeCClaim,
    qa_history: list[tuple[str, str]],
) -> tuple[str, int]:
    """Generate 1 question using 4-class AVeriTeC framing (no EIG / no logprobs)."""
    if isinstance(client, MockLLMClient):
        q = (
            f"Check official 2025-2026 audit, tariff, punctuality, or clinical registry data "
            f"(including broader totals vs narrow scopes) for: {item.claim}"
            if not qa_history
            else f"Is there contradicting or broader audited evidence for: {item.claim}"
        )
        return q, 1

    assert isinstance(client, OpenAILLMClient)
    prompt = CLASS_AWARE_FREE_TEMPLATE.format(
        claim=item.claim,
        claim_date=item.claim_date or "Unknown",
        metadata=_format_metadata(item),
        qa_history_block=format_qa_history(qa_history),
    )
    data = client._generate_json(
        system_prompt=CLASS_AWARE_FREE_SYSTEM,
        user_prompt=prompt,
        temperature=0.5,
    )
    q = str(data.get("question", "") or "").strip() or f"Verify: {item.claim}"
    return q, 1


def _propose_parallel_multi_queries(
    client: BaseLLMClient,
    item: AVeriTeCClaim,
    num_queries: int = 3,
) -> tuple[list[str], int]:
    """Generate `num_queries` orthogonal questions in 1 single LLM call (no EIG)."""
    if isinstance(client, MockLLMClient):
        return (
            [
                f"Official 2025-2026 audited data for: {item.claim}",
                f"Broader totals, counter-evidence, or cherry-picking check for: {item.claim}",
                f"Authoritative registry, filing, or release status as of {item.claim_date}: {item.claim}",
            ][:num_queries],
            1,
        )

    assert isinstance(client, OpenAILLMClient)
    prompt = PARALLEL_MULTI_QUERY_TEMPLATE.format(
        claim=item.claim,
        claim_date=item.claim_date or "Unknown",
        metadata=_format_metadata(item),
        num_queries=num_queries,
    )
    data = client._generate_json(
        system_prompt=PARALLEL_MULTI_QUERY_SYSTEM,
        user_prompt=prompt,
        temperature=0.5,
    )
    raw_qs = data.get("questions") or []
    questions = [str(q).strip() for q in raw_qs if str(q).strip()][:num_queries]
    if not questions:
        questions = [f"Verify: {item.claim}"]
    return questions, 1


def _judge_full_evidence(
    client: BaseLLMClient,
    item: AVeriTeCClaim,
    turns: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """Shared Full-Text LLM Judge used identically by EVERY evaluation method."""
    if isinstance(client, MockLLMClient):
        combined = " ".join(t["passages_text"].lower() for t in turns)
        if "increased by 6%" in combined and "scope 1" in combined:
            verdict: VerdictClass = "Conflicting Evidence/Cherrypicking"
            rationale = "Scope 1 fell 42%, but audited Scope 1+2+3 total emissions rose 6%."
        elif "9.5%" in combined and "did not lower" in combined:
            verdict = "Refuted"
            rationale = "Signed accord cut legacy wafer tariffs to 9.5%, not 0%."
        elif "96.8%" in combined and "96.1%" in combined:
            verdict = "Supported"
            rationale = "Audited 2025 average on-time arrival rate was 96.8% (>96%)."
        elif "double-blinded" in combined or "not yet available" in combined:
            verdict = "Not Enough Evidence"
            rationale = "Phase III efficacy readout remains blinded until Q4 2026."
        else:
            verdict = "Not Enough Evidence"
            rationale = "Mock judge found no decisive evidence in retrieved passages."
        return {"verdict": verdict, "confidence": 0.90, "rationale": rationale}, 1

    assert isinstance(client, OpenAILLMClient)
    prompt = FULL_TEXT_JUDGE_TEMPLATE.format(
        claim=item.claim,
        claim_date=item.claim_date or "Unknown",
        metadata=_format_metadata(item),
        evidence_block=_format_evidence_trace(turns),
    )
    data = client._generate_json(
        system_prompt=FULL_TEXT_JUDGE_SYSTEM,
        user_prompt=prompt,
        temperature=0.0,
    )
    verdict = client._normalize_verdict(data.get("verdict"))
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0)))
    except (TypeError, ValueError):
        conf = 0.0
    rationale = str(data.get("rationale", "") or "").strip()
    return {"verdict": verdict, "confidence": conf, "rationale": rationale}, 1


def _select_bed_question(
    client: BaseLLMClient,
    item: AVeriTeCClaim,
    qa_history: list[tuple[str, str]],
    num_candidates: int,
    proposer_temp: float,
    oracle_miss: float,
    oracle_eps: float,
    hypotheses: list[Any] | None = None,
) -> tuple[str, float, float, list[Any], int]:
    """Select the single question maximizing Class-Marginalized EIG I(C; Y | x)."""
    llm_calls = 0

    if isinstance(client, MockLLMClient):
        # Deterministic claim-aware mock BED selector so `--mock` exercises the full pipeline cleanly.
        hyps = hypotheses or client.generate_hypotheses(item.claim, item.claim_date)
        q = (
            f"Official audited total Scope 1 2 3 emissions, final tariff schedule, punctuality report, "
            f"or blinded Phase III clinical registry status for: {item.claim}"
            if not qa_history
            else f"Additional audited counter-evidence or official filing for: {item.claim}"
        )
        return q, 0.85, 0.90, hyps, 4 + num_candidates + num_candidates * len(hyps)

    if hypotheses is None:
        hypotheses = client.generate_hypotheses(
            claim=item.claim,
            claim_date=item.claim_date or "Unknown",
        )
        llm_calls += 4

    classes = [h.verdict_class for h in hypotheses]
    priors = normalize_class_priors(hypotheses)

    candidates = client.propose_candidates(
        claim=item.claim,
        claim_date=item.claim_date or "Unknown",
        qa_history=qa_history,
        num_candidates=num_candidates,
        temperature=proposer_temp,
    )
    llm_calls += len(candidates)

    scored: list[tuple[float, float, str]] = []
    for cand in candidates:
        raw_lik = client.score_likelihood_matrix(hypotheses, cand)
        llm_calls += len(hypotheses)
        noisy_lik = apply_oracle_noise(raw_lik, p_miss=oracle_miss, epsilon=oracle_eps)
        eig_cls = compute_eig_class_marginalized(priors, classes, noisy_lik)
        eig_hyp = compute_eig_hypothesis(priors, noisy_lik)
        scored.append((eig_cls, eig_hyp, cand.question))

    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    best_cls, best_hyp, best_q = scored[0]
    return best_q, best_cls, best_hyp, hypotheses, llm_calls


# ---------------------------------------------------------------------------
# Per-claim runner & classification / retrieval metrics
# ---------------------------------------------------------------------------


def evaluate_single_claim(
    item: AVeriTeCClaim,
    method: EvalMethod,
    client: BaseLLMClient,
    retriever: BaseRetriever,
    max_turns: int = 1,
    top_k: int = 3,
    num_candidates: int = 5,
    proposer_temp: float = 1.1,
    oracle_miss: float = 0.10,
    oracle_eps: float = 0.04,
) -> dict[str, Any]:
    """Run one method on one AVeriTeC claim and return a JSON-serializable record."""
    qa_history: list[tuple[str, str]] = []
    turns: list[dict[str, Any]] = []
    retrieved_urls: list[str] = []
    total_calls = 0
    hypotheses = None

    if method == "parallel_multi_query":
        num_q = 3
        k_per_q = max(1, (max_turns * top_k) // num_q)
        questions, calls = _propose_parallel_multi_queries(client, item, num_queries=num_q)
        total_calls += calls
        for q_idx, question in enumerate(questions, start=1):
            passages = retriever.retrieve(question, top_k=k_per_q)
            passages_text = _format_passages(passages)
            for p in passages:
                if p.source and p.source not in retrieved_urls:
                    retrieved_urls.append(p.source)
            turns.append(
                {
                    "turn": q_idx,
                    "question": question,
                    "cls_eig": None,
                    "hyp_eig": None,
                    "doc_ids": [p.doc_id for p in passages],
                    "urls": [p.source for p in passages],
                    "top_score": passages[0].score if passages else 0.0,
                    "passages_text": passages_text,
                }
            )
    else:
        for turn in range(1, max_turns + 1):
            cls_eig: float | None = None
            hyp_eig: float | None = None

            if method == "bed_select":
                question, cls_eig, hyp_eig, hypotheses, calls = _select_bed_question(
                    client=client,
                    item=item,
                    qa_history=qa_history,
                    num_candidates=num_candidates,
                    proposer_temp=proposer_temp,
                    oracle_miss=oracle_miss,
                    oracle_eps=oracle_eps,
                    hypotheses=hypotheses,
                )
                total_calls += calls
            elif method == "class_aware_free":
                question, calls = _propose_class_aware_free_question(client, item, qa_history)
                total_calls += calls
            else:
                if isinstance(client, MockLLMClient):
                    question = f"Search information about: {item.claim}"
                else:
                    dec = client.freeform_step(
                        claim=item.claim,
                        claim_date=item.claim_date or "Unknown",
                        qa_history=qa_history,
                        turn=turn,
                        max_turns=max_turns,
                        force_verdict=False,
                    )
                    question = dec.question or f"Verify: {item.claim}"
                total_calls += 1

            passages = retriever.retrieve(question, top_k=top_k)
            passages_text = _format_passages(passages)
            for p in passages:
                if p.source and p.source not in retrieved_urls:
                    retrieved_urls.append(p.source)

            # Compact answer summary fed into next turn's Q&A history (when max_turns > 1).
            summary_ans = passages[0].text[:260] if passages else "(no passage retrieved)"
            qa_history.append((question, summary_ans))

            turns.append(
                {
                    "turn": turn,
                    "question": question,
                    "cls_eig": round(cls_eig, 4) if cls_eig is not None else None,
                    "hyp_eig": round(hyp_eig, 4) if hyp_eig is not None else None,
                    "doc_ids": [p.doc_id for p in passages],
                    "urls": [p.source for p in passages],
                    "top_score": passages[0].score if passages else 0.0,
                    "passages_text": passages_text,
                }
            )

    judgment, judge_calls = _judge_full_evidence(client=client, item=item, turns=turns)
    total_calls += judge_calls

    norm_gold = {normalize_url(u) for u in item.gold_urls if u}
    norm_ret = {normalize_url(u) for u in retrieved_urls if u}
    gold_url_hit = bool(norm_gold & norm_ret) if norm_gold else None
    is_correct = (judgment["verdict"] == item.label) if item.label is not None else None

    return {
        "claim_id": item.claim_id,
        "method": method,
        "claim": item.claim,
        "claim_date": item.claim_date,
        "gold_label": item.label,
        "predicted_label": judgment["verdict"],
        "confidence": judgment["confidence"],
        "rationale": judgment["rationale"],
        "correct": is_correct,
        "gold_url_hit": gold_url_hit,
        "retrieved_urls": retrieved_urls,
        "gold_urls": item.gold_urls,
        "llm_calls": total_calls,
        "turns": turns,
    }


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Accuracy, 4-class Macro-F1, per-class F1, Gold-URL Recall, and Avg Calls."""
    labeled = [r for r in records if r.get("gold_label") is not None]
    n = len(labeled)
    accuracy = (sum(1 for r in labeled if r["correct"]) / n) if n else 0.0

    per_class: dict[str, dict[str, float]] = {}
    f1s_present: list[float] = []
    for cls in VERDICT_CLASSES:
        tp = sum(1 for r in labeled if r["gold_label"] == cls and r["predicted_label"] == cls)
        fp = sum(1 for r in labeled if r["gold_label"] != cls and r["predicted_label"] == cls)
        fn = sum(1 for r in labeled if r["gold_label"] == cls and r["predicted_label"] != cls)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": float(support),
        }
        if support > 0:
            f1s_present.append(f1)

    macro_f1 = (sum(f1s_present) / len(f1s_present)) if f1s_present else 0.0

    url_eligible = [r for r in records if r.get("gold_url_hit") is not None]
    url_recall = (
        sum(1 for r in url_eligible if r["gold_url_hit"]) / len(url_eligible)
        if url_eligible
        else 0.0
    )
    avg_calls = (sum(r["llm_calls"] for r in records) / len(records)) if records else 0.0

    return {
        "n": len(records),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "gold_url_recall": url_recall,
        "avg_calls": avg_calls,
        "per_class": per_class,
    }


def _load_existing_checkpoint(output_path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    done: dict[tuple[int, str], dict[str, Any]] = {}
    if not output_path.exists():
        return done
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        done[(int(rec["claim_id"]), str(rec["method"]))] = rec
    return done


def _print_summary(console: Console, by_method: dict[str, list[dict[str, Any]]]) -> None:
    table = Table(
        title="AVeriTeC Evaluation Summary (Shared Retriever + Shared Full-Text Judge)",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("Method", style="bold", no_wrap=True)
    table.add_column("N", justify="center", no_wrap=True)
    table.add_column("Acc", justify="right", no_wrap=True)
    table.add_column("Macro-F1", justify="right", no_wrap=True)
    table.add_column("URL Recall", justify="right", no_wrap=True)
    table.add_column("Avg Calls", justify="right", no_wrap=True)

    for method, recs in by_method.items():
        m = compute_metrics(recs)
        table.add_row(
            method,
            str(m["n"]),
            f"{m['accuracy'] * 100:.1f}%",
            f"{m['macro_f1']:.3f}",
            f"{m['gold_url_recall'] * 100:.1f}%",
            f"{m['avg_calls']:.1f}",
        )
    console.print(table)

    # Per-class F1 breakdown table
    cls_table = Table(
        title="Per-Class F1 Breakdown",
        box=box.SIMPLE_HEAVY,
    )
    cls_table.add_column("Method", style="bold", no_wrap=True)
    cls_table.add_column("Supported", justify="right", no_wrap=True)
    cls_table.add_column("Refuted", justify="right", no_wrap=True)
    cls_table.add_column("Conflicting", justify="right", no_wrap=True)
    cls_table.add_column("NEI", justify="right", no_wrap=True)

    for method, recs in by_method.items():
        pc = compute_metrics(recs)["per_class"]
        cls_table.add_row(
            method,
            f"{pc['Supported']['f1']:.3f}",
            f"{pc['Refuted']['f1']:.3f}",
            f"{pc['Conflicting Evidence/Cherrypicking']['f1']:.3f}",
            f"{pc['Not Enough Evidence']['f1']:.3f}",
        )
    console.print(cls_table)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Modular AVeriTeC Evaluation Runner (works on mock_averitec and official AVeriTeC)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/mock_averitec",
        help="Directory containing `dev.json` and `knowledge_store/<claim_id>.json`.",
    )
    parser.add_argument(
        "--claims-file",
        type=str,
        default="dev.json",
        help="Claims filename inside --data-dir (default: dev.json).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["bed_select", "class_aware_free", "free", "parallel_multi_query"],
        default=["bed_select", "class_aware_free", "free"],
        help="Methods to evaluate side-by-side.",
    )
    parser.add_argument(
        "--stream-hf-split",
        type=str,
        choices=["dev", "train"],
        default=None,
        help="Stream per-claim knowledge stores on demand from HuggingFace ZIPs and delete temp files after each claim.",
    )
    parser.add_argument(
        "--claim-workers",
        type=int,
        default=1,
        help="Number of claims to evaluate concurrently (default: 1; use 3-4 for large batches).",
    )
    parser.add_argument(
        "--retriever",
        type=str,
        choices=["bm25", "faiss", "hybrid"],
        default="bm25",
        help="Retriever backend: 'bm25' (lexical), 'faiss' (full dense mxbai-embed-large-v1), or 'hybrid' (BM25->dense).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="mixedbread-ai/mxbai-embed-large-v1",
        help="HuggingFace embedding model for --retriever faiss/hybrid.",
    )
    parser.add_argument(
        "--embed-cache-dir",
        type=str,
        default=None,
        help="Optional directory to cache dense passage embeddings (.npy) across runs.",
    )
    parser.add_argument(
        "--hybrid-pool",
        type=int,
        default=300,
        help="BM25 candidate pool size reranked by dense embeddings when --retriever hybrid.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max number of claims to evaluate.")
    parser.add_argument("--max-turns", type=int, default=1, help="Search turns per claim (1 = strictly myopic).")
    parser.add_argument("--top-k", type=int, default=3, help="Passages retrieved per search query.")
    parser.add_argument("--chunk-sentences", type=int, default=8, help="Sentences per knowledge-store chunk.")
    parser.add_argument("--stride", type=int, default=6, help="Sentence stride between chunks.")
    parser.add_argument("--num-candidates", type=int, default=5, help="BED candidate questions M per turn.")
    parser.add_argument("--proposer-temp", type=float, default=0.6, help="BED candidate proposer temperature.")
    parser.add_argument("--oracle-miss", type=float, default=0.10, help="Noisy-oracle Bucket D miss probability.")
    parser.add_argument("--oracle-eps", type=float, default=0.04, help="Noisy-oracle uniform confusion noise.")
    parser.add_argument("--logprob-temp", type=float, default=1.0, help="Logprob softmax temperature.")
    parser.add_argument("--model", type=str, default=None, help="Override OPENAI_MODEL from .env.")
    parser.add_argument(
        "--output",
        type=str,
        default="results/averitec_eval.jsonl",
        help="JSONL checkpoint/output file (resumes automatically unless --overwrite is passed).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing checkpoint and rerun all.")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic mock LLM (no API key).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()

    data_dir = Path(args.data_dir)
    claims = load_averitec_claims(data_dir / args.claims_file, limit=args.limit)
    client: BaseLLMClient = (
        MockLLMClient()
        if args.mock
        else OpenAILLMClient(model=args.model, logprob_temperature=args.logprob_temp)
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output_path.exists():
        output_path.unlink()

    completed = _load_existing_checkpoint(output_path)

    console.print(
        Panel(
            f"[bold]Dataset:[/bold] {data_dir / args.claims_file} ({len(claims)} claims)\n"
            f"[bold]Methods:[/bold] {', '.join(args.methods)}\n"
            f"[bold]Retriever:[/bold] {args.retriever} (top_k={args.top_k})  |  "
            f"[bold]Max Turns:[/bold] {args.max_turns}\n"
            f"[bold]Backend:[/bold] {'MOCK (offline)' if args.mock else getattr(client, 'model', 'live')}  |  "
            f"[bold]Checkpoint:[/bold] {output_path}",
            title="[bold white]AVeriTeC Evaluation Harness[/bold white]",
            border_style="bright_blue",
            expand=False,
        )
    )

    remote_ks = RemoteKnowledgeStoreClient(split=args.stream_hf_split) if args.stream_hf_split else None
    if remote_ks is not None:
        # Pre-warm remote ZIP central directory index(es) once on the main thread.
        seen_zips: set[str] = set()
        for item in claims:
            from fetch_averitec_dev import get_remote_zip_url

            zurl = get_remote_zip_url(args.stream_hf_split, item.claim_id)
            if zurl not in seen_zips:
                console.print(f"[dim]Indexing remote ZIP directory: {zurl}[/dim]")
                remote_ks._get_index(zurl)
                seen_zips.add(zurl)

    io_lock = threading.Lock()
    by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in args.methods}
    progress_count = 0

    def _process_claim(item: AVeriTeCClaim) -> list[tuple[str, dict[str, Any]]]:
        nonlocal progress_count
        pending_methods = [m for m in args.methods if (item.claim_id, m) not in completed]
        cached_results = [
            (m, completed[(item.claim_id, m)])
            for m in args.methods
            if (item.claim_id, m) in completed
        ]
        if not pending_methods:
            with io_lock:
                progress_count += 1
            return cached_results

        # Load knowledge store either from local disk or streamed temp file (deleted immediately after).
        local_ks = resolve_knowledge_store_path(data_dir, item.claim_id)
        if local_ks.exists():
            passages = load_knowledge_store(
                local_ks,
                claim_id=item.claim_id,
                chunk_sentences=args.chunk_sentences,
                stride=args.stride,
            )
            retriever = build_retriever(
                passages,
                backend=args.retriever,
                embed_model=args.embed_model,
                cache_dir=args.embed_cache_dir,
                hybrid_pool=args.hybrid_pool,
            )
        elif remote_ks is not None:
            with tempfile.TemporaryDirectory(prefix=f"av_ks_{item.claim_id}_") as tmpdir:
                tmp_ks = Path(tmpdir) / f"{item.claim_id}.json"
                remote_ks.extract_to_file(item.claim_id, tmp_ks)
                passages = load_knowledge_store(
                    tmp_ks,
                    claim_id=item.claim_id,
                    chunk_sentences=args.chunk_sentences,
                    stride=args.stride,
                )
            retriever = build_retriever(
                passages,
                backend=args.retriever,
                embed_model=args.embed_model,
                cache_dir=args.embed_cache_dir,
                hybrid_pool=args.hybrid_pool,
            )
        else:
            raise FileNotFoundError(f"Knowledge store not found: {local_ks}")

        fresh_results: list[tuple[str, dict[str, Any]]] = []
        for method in pending_methods:
            rec = evaluate_single_claim(
                item=item,
                method=method,
                client=client,
                retriever=retriever,
                max_turns=args.max_turns,
                top_k=args.top_k,
                num_candidates=args.num_candidates,
                proposer_temp=args.proposer_temp,
                oracle_miss=args.oracle_miss,
                oracle_eps=args.oracle_eps,
            )
            with io_lock:
                with output_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                status = "[green]PASS[/green]" if rec["correct"] else "[red]FAIL[/red]"
                url_str = "URL:hit" if rec["gold_url_hit"] else "URL:miss"
                console.print(
                    f"[{progress_count + 1}/{len(claims)}] claim={item.claim_id:<4} "
                    f"method=[bold]{method:<20}[/bold] pred={rec['predicted_label']:<34} "
                    f"gold={str(item.label):<34} {status} ({url_str}, calls={rec['llm_calls']})"
                )
            fresh_results.append((method, rec))

        with io_lock:
            progress_count += 1
        return cached_results + fresh_results

    if args.claim_workers <= 1:
        for item in claims:
            try:
                for method, rec in _process_claim(item):
                    by_method[method].append(rec)
            except Exception as exc:
                console.print(f"[bold red]ERROR[/bold red] claim={item.claim_id}: {exc}")
    else:
        with ThreadPoolExecutor(max_workers=args.claim_workers) as pool:
            futs = {pool.submit(_process_claim, item): item for item in claims}
            for fut in as_completed(futs):
                item = futs[fut]
                try:
                    for method, rec in fut.result():
                        by_method[method].append(rec)
                except Exception as exc:
                    console.print(f"[bold red]ERROR[/bold red] claim={item.claim_id}: {exc}")

    console.rule("[bold white]Results[/bold white]")
    _print_summary(console, by_method)


if __name__ == "__main__":
    main()
