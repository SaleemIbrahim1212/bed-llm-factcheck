"""Controlled myopic experiment: BED-Select + Free LLM Judge vs. Free-Select + Free LLM Judge.

Tests a lower/older model (e.g., meta-llama/llama-3.1-8b-instruct, Dec 2023 cutoff) on 4
post-cutoff (2025-2026) claims covering all 4 AVeriTeC verdict classes, where pretraining
memory cannot answer the claim.

Every method uses the EXACT SAME retriever and EXACT SAME full-passage LLM verdict judge
(no A/B/C/D bottleneck on verdict judgment). The ONLY difference between `bed_myopic` and
`free_myopic` is which single question is selected on Turn 1.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from bed_math import (
    apply_oracle_noise,
    compute_eig_class_marginalized,
    compute_eig_hypothesis,
    normalize_class_priors,
)
from llm_client import OpenAILLMClient
from models import VERDICT_CLASSES, RetrievedPassage, VerdictClass
from retriever import BM25ToyRetriever

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial fact-checking judge evaluating a claim strictly against the "
    "provided evidence passage using the 4 AVeriTeC verdict classes. Return strictly valid JSON."
)

JUDGE_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}

Investigative Question Asked:
{question}

Retrieved Evidence Passage:
{passage}

Choose the single best AVeriTeC verdict label based STRICTLY on the retrieved passage above:
- "Supported": The passage directly confirms the claim under standard definitions with no major counter-evidence.
- "Refuted": The passage directly contradicts the claim (wrong value, failed proposal, or debunked statement).
- "Conflicting Evidence/Cherrypicking": The passage shows the claim holds only under a narrow/cherry-picked subset or scope while the broader standard metric contradicts it.
- "Not Enough Evidence": The passage does not contain sufficient or released data to confirm or refute the claim.

Return strictly valid JSON:
{{
  "verdict": "Supported" | "Refuted" | "Conflicting Evidence/Cherrypicking" | "Not Enough Evidence",
  "confidence": 0.0,
  "rationale": "1-2 sentence justification grounded strictly in the retrieved passage."
}}
"""


@dataclass
class BenchmarkCase:
    case_id: str
    claim: str
    claim_date: str
    gold_verdict: VerdictClass
    corpus: list[RetrievedPassage]


POST_CUTOFF_BENCHMARK: list[BenchmarkCase] = [
    BenchmarkCase(
        case_id="case-01-cherrypick",
        claim="NordGrid Energy cut its total carbon emissions by 42% in 2025 compared to 2022.",
        claim_date="2026-05-15",
        gold_verdict="Conflicting Evidence/Cherrypicking",
        corpus=[
            RetrievedPassage(
                doc_id="ng-01",
                title="NordGrid Energy 2025 Sustainability Press Release",
                source="NordGrid Corporate Newsroom (Feb 2026)",
                text=(
                    "NordGrid Energy announced today that it cut its Scope 1 direct carbon emissions "
                    "by 42% in 2025 compared to 2022 following the retirement of two legacy coal units. "
                    "Executives celebrated the 42% reduction as a milestone in direct plant decarbonization."
                ),
            ),
            RetrievedPassage(
                doc_id="ng-02",
                title="Independent 2025 ESG Audit of NordGrid Energy Total Emissions (Scope 1, 2 & 3)",
                source="Nordic Climate Audit Bureau (Apr 2026)",
                text=(
                    "While NordGrid Energy's Scope 1 direct emissions fell 42% from 2022 to 2025 after "
                    "closing two coal plants, the company replaced that power by buying wholesale electricity "
                    "from third-party coal generators. Consequently, NordGrid's audited total carbon emissions "
                    "(Scope 1 + Scope 2 + Scope 3 combined) actually increased by 6% between 2022 and 2025, "
                    "directly contradicting claims of a 42% total emissions cut."
                ),
            ),
            RetrievedPassage(
                doc_id="ng-03",
                title="NordGrid Energy FY2025 Financial Results",
                source="European Utilities Quarterly (Mar 2026)",
                text=(
                    "NordGrid Energy posted FY2025 revenue of EUR 4.8 billion and increased its annual "
                    "shareholder dividend by 5%, citing lower fuel procurement costs."
                ),
            ),
            RetrievedPassage(
                doc_id="ng-04",
                title="EU CSRD 2025 Corporate Emissions Reporting Standards",
                source="European Commission Sustainability Guidelines (2025)",
                text=(
                    "Under the EU Corporate Sustainability Reporting Directive (CSRD) effective in 2025, "
                    "large utilities must report full Scope 1, Scope 2, and Scope 3 greenhouse gas totals "
                    "rather than reporting Scope 1 direct plant emissions alone."
                ),
            ),
            RetrievedPassage(
                doc_id="ng-05",
                title="BalticGrid Expands Offshore Wind Fleet in 2025",
                source="Northern Energy Wire (Jan 2026)",
                text=(
                    "Competing utility BalticGrid commissioned 1.2 GW of offshore wind capacity in late 2025, "
                    "lowering regional wholesale electricity prices."
                ),
            ),
            RetrievedPassage(
                doc_id="ng-06",
                title="NordGrid 2022 Baseline Emissions Inventory",
                source="NordGrid ESG Archive (2023)",
                text=(
                    "In its 2022 baseline inventory, NordGrid recorded 6.1 million tonnes CO2e in Scope 1, "
                    "0.9 million tonnes in Scope 2, and 4.0 million tonnes in Scope 3 (11.0 million tonnes total)."
                ),
            ),
        ],
    ),
    BenchmarkCase(
        case_id="case-02-refuted",
        claim="The 2025 Pacific Rim Semiconductor Accord reduced average U.S. wafer import tariffs from 18% to 0%.",
        claim_date="2026-04-10",
        gold_verdict="Refuted",
        corpus=[
            RetrievedPassage(
                doc_id="pr-01",
                title="Final Tariff Schedule of the 2025 Pacific Rim Semiconductor Accord",
                source="Office of the U.S. Trade Representative / WTO Filing (Dec 2025)",
                text=(
                    "Under the signed November 2025 Pacific Rim Semiconductor Accord, average U.S. import "
                    "tariffs on legacy 28nm+ silicon wafers were reduced from 18% to 9.5% over a five-year "
                    "phase-in, while tariffs on advanced sub-7nm wafers remained unchanged at 25%. The final "
                    "accord did NOT lower average wafer import tariffs to 0%."
                ),
            ),
            RetrievedPassage(
                doc_id="pr-02",
                title="Early 2024 Draft Proposal for Pacific Rim Semiconductor Talks",
                source="Asia-Pacific Trade Monitor (Mar 2024)",
                text=(
                    "An early March 2024 negotiating draft floated eliminating U.S. wafer tariffs from 18% to 0%, "
                    "but domestic manufacturing groups opposed zero-tariff terms ahead of the 2025 Tokyo summit."
                ),
            ),
            RetrievedPassage(
                doc_id="pr-03",
                title="Global Silicon Wafer Shipments Report 2025",
                source="SEMI Industry Statistics (Feb 2026)",
                text=(
                    "Global silicon wafer area shipments grew 11.4% in 2025 driven by AI datacenter demand "
                    "and automotive microcontroller restocking."
                ),
            ),
            RetrievedPassage(
                doc_id="pr-04",
                title="Signatories to the 2025 Pacific Rim Semiconductor Accord",
                source="Pacific Trade Secretariat (Nov 2025)",
                text=(
                    "Five economies signed the 2025 Pacific Rim Semiconductor Accord in Tokyo: the United States, "
                    "Japan, South Korea, Taiwan, and Singapore."
                ),
            ),
            RetrievedPassage(
                doc_id="pr-05",
                title="Q1 2026 Consumer Electronics Pricing Index",
                source="TechRetail Analytics (Apr 2026)",
                text=(
                    "Average U.S. retail prices for laptops and smartphones rose 3.8% in Q1 2026 due to "
                    "higher memory component prices."
                ),
            ),
            RetrievedPassage(
                doc_id="pr-06",
                title="Supply-Chain Resilience Clauses in the 2025 Accord",
                source="Journal of Semiconductor Policy (Jan 2026)",
                text=(
                    "Alongside partial tariff adjustments, the 2025 accord created an emergency wafer-sharing "
                    "protocol for earthquake or shipping disruptions."
                ),
            ),
        ],
    ),
    BenchmarkCase(
        case_id="case-03-supported",
        claim="Veridian Rail's Alpine Tunnel Line achieved an average on-time arrival rate above 96% throughout 2025.",
        claim_date="2026-03-20",
        gold_verdict="Supported",
        corpus=[
            RetrievedPassage(
                doc_id="vr-01",
                title="2025 Annual Rail Punctuality Report — Veridian Rail Alpine Tunnel Line",
                source="European Rail Performance Authority (Feb 2026)",
                text=(
                    "Audited 2025 operating statistics confirm that Veridian Rail's Alpine Tunnel Line "
                    "achieved a full-year average on-time arrival rate of 96.8% under the standard 5-minute "
                    "European punctuality definition, staying above 96.1% in every quarter of 2025 with no "
                    "excluded weather cancellations."
                ),
            ),
            RetrievedPassage(
                doc_id="vr-02",
                title="Independent Passenger Audit of 2025 European Rail Lines",
                source="Consumer Rail Watch (Mar 2026)",
                text=(
                    "Independent station-clock monitoring verified Veridian Rail's 96.8% on-time arrival "
                    "figure on the Alpine Tunnel Line in 2025, ranking it first among cross-border Alpine corridors."
                ),
            ),
            RetrievedPassage(
                doc_id="vr-03",
                title="Veridian Rail 2025 Fare Adjustments",
                source="Alpine Commuter News (Jan 2025)",
                text=(
                    "Veridian Rail increased first-class ticket prices by 7% in January 2025 while keeping "
                    "commuter season passes unchanged."
                ),
            ),
            RetrievedPassage(
                doc_id="vr-04",
                title="Historical 2021 Alpine Tunnel Performance Prior to Signaling Upgrade",
                source="Transport Archive (2022)",
                text=(
                    "Before automated digital signaling was installed in 2023, Veridian Rail's Alpine Tunnel "
                    "Line averaged an 88.4% on-time arrival rate in 2021."
                ),
            ),
            RetrievedPassage(
                doc_id="vr-05",
                title="Veridian Rail Coastal Express 2025 Punctuality",
                source="European Rail Performance Authority (Feb 2026)",
                text=(
                    "By contrast, Veridian Rail's separate Coastal Express route averaged 89.2% on-time arrivals "
                    "in 2025 due to summer bridge repairs."
                ),
            ),
            RetrievedPassage(
                doc_id="vr-06",
                title="Alpine Tunnel Overnight Freight Maintenance Windows",
                source="Rail Infrastructure Weekly (Nov 2025)",
                text=(
                    "Scheduled overnight maintenance windows between 01:00 and 04:30 did not disrupt daytime "
                    "passenger schedules on the Alpine Tunnel Line during 2025."
                ),
            ),
        ],
    ),
    BenchmarkCase(
        case_id="case-04-nei",
        claim="Helios BioLabs' Phase III trial of compound HB-409 reduced migraine frequency by more than 60% compared to placebo.",
        claim_date="2026-06-01",
        gold_verdict="Not Enough Evidence",
        corpus=[
            RetrievedPassage(
                doc_id="hb-01",
                title="ClinicalTrials Registry Status: Helios BioLabs HB-409 Phase III Study",
                source="Global Clinical Trials Registry (May 2026)",
                text=(
                    "Helios BioLabs completed patient enrollment (n=840) for its randomized Phase III "
                    "placebo-controlled migraine trial of compound HB-409 in February 2026. The study remains "
                    "double-blinded; no interim or final Phase III efficacy results comparing HB-409 against "
                    "placebo have been unblinded or released, with topline data scheduled for Q4 2026."
                ),
            ),
            RetrievedPassage(
                doc_id="hb-02",
                title="2024 Phase IIa Open-Label Pilot Results for HB-409",
                source="Headache Therapeutics Journal (Oct 2024)",
                text=(
                    "In a small 2024 open-label Phase IIa pilot (n=42) without a placebo control arm, HB-409 "
                    "was associated with a 48% reduction in monthly migraine days. Authors emphasized that "
                    "placebo-controlled Phase III efficacy data is not yet available."
                ),
            ),
            RetrievedPassage(
                doc_id="hb-03",
                title="Helios BioLabs Stock Climbs on Phase III Enrollment Completion",
                source="Biotech Market Wire (Feb 2026)",
                text=(
                    "Shares of Helios BioLabs rose 14% after the company announced ahead-of-schedule enrollment "
                    "completion for its Phase III HB-409 migraine trial."
                ),
            ),
            RetrievedPassage(
                doc_id="hb-04",
                title="FDA Fast Track Designation for HB-409",
                source="Regulatory Pharma Brief (Dec 2024)",
                text=(
                    "The FDA granted Fast Track designation to HB-409 in late 2024 based on unmet clinical need "
                    "and early safety tolerability, prior to Phase III efficacy evaluation."
                ),
            ),
            RetrievedPassage(
                doc_id="hb-05",
                title="Competitor Migraine Drug NovaCGRP 2025 Phase III Readout",
                source="Neurology Today (Sep 2025)",
                text=(
                    "Rival therapy NovaCGRP reported a 52% reduction in monthly migraine frequency versus "
                    "placebo in its 2025 Phase III readout."
                ),
            ),
            RetrievedPassage(
                doc_id="hb-06",
                title="Helios BioLabs Q1 2026 Investor Call Transcript",
                source="Earnings Call Summary (May 2026)",
                text=(
                    "During the Q1 2026 earnings call, Helios BioLabs' CEO confirmed the Phase III HB-409 "
                    "database remains strictly blinded and declined to speculate on efficacy percentages "
                    "prior to Q4 2026 unblinding."
                ),
            ),
        ],
    ),
]


def judge_with_llm(
    client: OpenAILLMClient,
    claim: str,
    claim_date: str,
    question: str,
    passage_text: str,
) -> dict[str, Any]:
    """Shared full-passage LLM verdict judge (no A/B/C/D bottleneck)."""
    prompt = JUDGE_TEMPLATE.format(
        claim=claim,
        claim_date=claim_date,
        question=question,
        passage=passage_text,
    )
    data = client._generate_json(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.0,
    )
    verdict = client._normalize_verdict(data.get("verdict"))
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0)))
    except (TypeError, ValueError):
        conf = 0.0
    rationale = str(data.get("rationale", "") or "").strip()
    return {"verdict": verdict, "confidence": conf, "rationale": rationale}


def run_case(
    client: OpenAILLMClient,
    case: BenchmarkCase,
    num_candidates: int,
    proposer_temp: float,
    oracle_miss: float,
    oracle_eps: float,
    console: Console,
) -> dict[str, Any]:
    retriever = BM25ToyRetriever(corpus=case.corpus)

    console.rule(f"[bold cyan]{case.case_id}[/bold cyan] (Gold: {case.gold_verdict})")
    console.print(f"[bold]Claim:[/bold] {case.claim}  [dim]({case.claim_date})[/dim]")

    # 1. Zero-shot cutoff sanity check (no retrieval)
    zero_shot = judge_with_llm(
        client=client,
        claim=case.claim,
        claim_date=case.claim_date,
        question="(None — no search performed)",
        passage_text="(No external passage retrieved. Answer only if verified.)",
    )

    # 2. Free-Myopic: LLM freely asks 1 question -> BM25 top-1 -> Shared LLM Judge
    free_decision = client.freeform_step(
        claim=case.claim,
        claim_date=case.claim_date,
        qa_history=[],
        turn=1,
        max_turns=1,
        force_verdict=False,
    )
    free_q = free_decision.question or f"What authoritative evidence checks: {case.claim}"
    free_doc = retriever.retrieve(free_q, top_k=1)[0]
    free_judgment = judge_with_llm(
        client=client,
        claim=case.claim,
        claim_date=case.claim_date,
        question=free_q,
        passage_text=f"[{free_doc.doc_id}] {free_doc.title} ({free_doc.source}): {free_doc.text}",
    )

    # 3. BED-Myopic: Class-Stratified EIG selects 1 of M candidates -> BM25 top-1 -> Shared LLM Judge
    hyps = client.generate_hypotheses(claim=case.claim, claim_date=case.claim_date)
    classes = [h.verdict_class for h in hyps]
    priors = normalize_class_priors(hyps)
    candidates = client.propose_candidates(
        claim=case.claim,
        claim_date=case.claim_date,
        qa_history=[],
        num_candidates=num_candidates,
        temperature=proposer_temp,
    )

    scored = []
    for cand in candidates:
        raw_lik = client.score_likelihood_matrix(hyps, cand)
        lik = apply_oracle_noise(raw_lik, p_miss=oracle_miss, epsilon=oracle_eps)
        eig_cls = compute_eig_class_marginalized(priors, classes, lik)
        eig_hyp = compute_eig_hypothesis(priors, lik)
        scored.append((eig_cls, eig_hyp, cand))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best_cls_eig, best_hyp_eig, best_cand = scored[0]
    bed_q = best_cand.question
    bed_doc = retriever.retrieve(bed_q, top_k=1)[0]
    bed_judgment = judge_with_llm(
        client=client,
        claim=case.claim,
        claim_date=case.claim_date,
        question=bed_q,
        passage_text=f"[{bed_doc.doc_id}] {bed_doc.title} ({bed_doc.source}): {bed_doc.text}",
    )

    # Print case breakdown
    tbl = Table(box=box.ROUNDED, show_lines=True)
    tbl.add_column("Method", style="bold", no_wrap=True)
    tbl.add_column("Selected Question", ratio=1)
    tbl.add_column("Doc", no_wrap=True)
    tbl.add_column("Judge Verdict", no_wrap=True)
    tbl.add_column("Match", justify="center", no_wrap=True)

    for label, q_str, doc_str, j in [
        ("no_search", "(none)", "-", zero_shot),
        ("free_myopic", free_q, f"{free_doc.doc_id} ({free_doc.score:.1f})", free_judgment),
        (
            f"bed_myopic\n(EIG={best_cls_eig:.3f})",
            bed_q,
            f"{bed_doc.doc_id} ({bed_doc.score:.1f})",
            bed_judgment,
        ),
    ]:
        ok = j["verdict"] == case.gold_verdict
        ok_txt = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        tbl.add_row(label, q_str, doc_str, f"{j['verdict']} ({j['confidence']:.2f})", ok_txt)
    console.print(tbl)

    return {
        "case_id": case.case_id,
        "claim": case.claim,
        "claim_date": case.claim_date,
        "gold_verdict": case.gold_verdict,
        "no_search": {**zero_shot, "correct": zero_shot["verdict"] == case.gold_verdict},
        "free_myopic": {
            "question": free_q,
            "doc_id": free_doc.doc_id,
            "doc_title": free_doc.title,
            "bm25_score": free_doc.score,
            **free_judgment,
            "correct": free_judgment["verdict"] == case.gold_verdict,
        },
        "bed_myopic": {
            "question": bed_q,
            "cls_eig": round(best_cls_eig, 4),
            "hyp_eig": round(best_hyp_eig, 4),
            "all_candidate_eigs": [
                {"question": c.question, "cls_eig": round(ec, 4), "hyp_eig": round(eh, 4)}
                for ec, eh, c in scored
            ],
            "doc_id": bed_doc.doc_id,
            "doc_title": bed_doc.title,
            "bm25_score": bed_doc.score,
            **bed_judgment,
            "correct": bed_judgment["verdict"] == case.gold_verdict,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled Myopic BED-Select + Shared LLM Judge vs Free-Select Experiment"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/llama-3.1-8b-instruct",
        help="OpenRouter model with an older cutoff (default: meta-llama/llama-3.1-8b-instruct).",
    )
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--proposer-temp", type=float, default=1.1)
    parser.add_argument("--oracle-miss", type=float, default=0.10)
    parser.add_argument("--oracle-eps", type=float, default=0.04)
    parser.add_argument("--logprob-temp", type=float, default=1.0)
    parser.add_argument(
        "--out",
        type=str,
        default="results/myopic_llama31_8b.json",
        help="Path to save structured JSON experiment results.",
    )
    args = parser.parse_args()

    console = Console()
    client = OpenAILLMClient(model=args.model, logprob_temperature=args.logprob_temp)

    console.print(
        Panel(
            f"[bold]Model:[/bold] {args.model} (Dec 2023 cutoff)\n"
            f"[bold]Protocol:[/bold] Strictly Myopic (1 question -> BM25 top-1 -> Shared Full-Text LLM Judge)\n"
            f"[bold]Claims:[/bold] 4 post-cutoff (2025-2026) claims across all 4 AVeriTeC classes\n"
            f"[bold]BED Config:[/bold] M={args.num_candidates}, temp={args.proposer_temp}, "
            f"p_miss={args.oracle_miss}, eps={args.oracle_eps}",
            title="[bold white]Myopic BED-Select + Free LLM Judge Experiment[/bold white]",
            border_style="bright_blue",
            expand=False,
        )
    )

    records = []
    for case in POST_CUTOFF_BENCHMARK:
        rec = run_case(
            client=client,
            case=case,
            num_candidates=args.num_candidates,
            proposer_temp=args.proposer_temp,
            oracle_miss=args.oracle_miss,
            oracle_eps=args.oracle_eps,
            console=console,
        )
        records.append(rec)

    # Overall summary table
    console.rule("[bold white]Overall Myopic Accuracy Summary[/bold white]")
    summary = Table(box=box.ROUNDED)
    summary.add_column("Method", style="bold")
    summary.add_column("Correct / Total", justify="center")
    summary.add_column("Accuracy", justify="right")
    summary.add_column("Avg Calls / Claim", justify="right")

    n = len(records)
    for key, label, calls in [
        ("no_search", "No Retrieval (Cutoff Check)", "1"),
        ("free_myopic", "Free-Myopic + Shared LLM Judge", "2"),
        ("bed_myopic", "BED-Myopic (Class EIG) + Shared LLM Judge", f"{4 + args.num_candidates + args.num_candidates * 8 + 1}"),
    ]:
        hits = sum(1 for r in records if r[key]["correct"])
        summary.add_row(label, f"{hits} / {n}", f"{(100.0 * hits / n):.1f}%", calls)
    console.print(summary)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "config": vars(args),
                "results": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"\nSaved JSON results to [bold]{out_path}[/bold]")


if __name__ == "__main__":
    main()
