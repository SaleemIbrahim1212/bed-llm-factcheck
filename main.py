"""CLI runner for the Class-Stratified BED-LLM Fact-Checking Loop."""

from __future__ import annotations

import argparse
from typing import Literal

import numpy as np
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from bed_math import (
    apply_oracle_noise,
    bayes_update,
    compute_eig_class_marginalized,
    compute_eig_hypothesis,
    marginalize_class_posteriors,
    normalize_class_priors,
)
from llm_client import BaseLLMClient, MockLLMClient, OpenAILLMClient
from models import (
    ANSWER_BUCKETS,
    OPTION_D_TEXT,
    VERDICT_CLASSES,
    CandidateQuestion,
    Hypothesis,
    MappedAnswer,
    ScoredCandidate,
    TurnRecord,
    VerdictClass,
    VerificationResult,
)
from retriever import BaseRetriever, BM25ToyRetriever

DEFAULT_CLAIM = "Coffee is the second most traded commodity in the world after oil."
DEFAULT_CLAIM_DATE = "2026-06-24"

CLASS_STYLES: dict[str, str] = {
    "Supported": "green",
    "Refuted": "red",
    "Conflicting Evidence/Cherrypicking": "yellow",
    "Not Enough Evidence": "cyan",
}


ObjectiveType = Literal["hypothesis", "class", "baseline", "free"]


def _styled_class(verdict_class: str) -> Text:
    return Text(verdict_class, style=f"bold {CLASS_STYLES.get(verdict_class, 'white')}")


def _print_header(
    console: Console,
    claim: str,
    claim_date: str,
    objective: ObjectiveType,
    mock: bool,
    threshold: float,
    max_turns: int,
    model_name: str | None = None,
    oracle_miss: float = 0.0,
    oracle_eps: float = 0.0,
    logprob_temp: float = 1.0,
) -> None:
    if mock:
        mode_label = "MOCK (offline deterministic)"
    else:
        mode_label = f"LIVE ({model_name or 'configured via .env'})"
    if objective == "class":
        obj_label = "Class-Marginalized EIG: I(C; Y | x)"
    elif objective == "hypothesis":
        obj_label = "Hypothesis-Level EIG: I(Theta; Y | x)"
    elif objective == "baseline":
        obj_label = "Bucketed No-EIG Baseline (M=1, Bayes update)"
    else:
        obj_label = "Free-Form LLM Baseline (unconstrained Q+A, no BED/buckets)"
    noise_label = (
        "N/A (free-form)"
        if objective == "free"
        else (
            f"p_miss={oracle_miss:.2f}, eps={oracle_eps:.2f}, temp={logprob_temp:.1f}"
            if (oracle_miss > 0.0 or oracle_eps > 0.0 or logprob_temp != 1.0)
            else "noiseless (raw)"
        )
    )
    body = (
        f"[bold]Claim:[/bold] {claim}\n"
        f"[bold]Claim Date:[/bold] {claim_date}\n"
        f"[bold]Objective:[/bold] [magenta]{obj_label}[/magenta]\n"
        f"[bold]Backend:[/bold] {mode_label}  |  [bold]Oracle Channel:[/bold] {noise_label}\n"
        f"[bold]Threshold:[/bold] {threshold:.2f}  |  [bold]Max Turns:[/bold] {max_turns}"
    )
    console.print(
        Panel(
            body,
            title="[bold white]Class-Stratified BED-LLM Fact-Checking Loop[/bold white]",
            border_style="bright_blue",
            expand=False,
        )
    )


def _print_turn_zero(
    console: Console,
    hypotheses: list[Hypothesis],
    priors: np.ndarray,
    class_priors: dict[str, float],
) -> None:
    table = Table(
        title="Turn 0: Class-Stratified Hypothesis Pool & Priors",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("ID", style="bold", width=4)
    table.add_column("Verdict Class", width=26)
    table.add_column("Prior", justify="right", width=8)
    table.add_column("World-State Hypothesis", ratio=1)

    for hyp, prior in zip(hypotheses, priors.tolist()):
        table.add_row(
            hyp.id,
            _styled_class(hyp.verdict_class),
            f"{prior:.4f}",
            hyp.description,
        )
    console.print(table)

    summary_parts = [
        f"[{CLASS_STYLES.get(cls, 'white')}]{cls}[/{CLASS_STYLES.get(cls, 'white')}]: {prob:.3f}"
        for cls, prob in class_priors.items()
    ]
    console.print(
        Panel(
            "  |  ".join(summary_parts),
            title="Initial Verdict Class Priors (Sum = 1.000)",
            border_style="dim",
            expand=False,
        )
    )


def _print_candidates_table(
    console: Console,
    turn: int,
    scored_candidates: list[ScoredCandidate],
    winning_index: int,
    objective: ObjectiveType,
) -> None:
    table = Table(
        title=f"Turn {turn}: Candidate Questions & Rao-Blackwellized EIG Scores",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("#", width=6, justify="center")
    table.add_column("Candidate Natural-Language Question & Buckets", ratio=1)
    table.add_column(
        "Hyp EIG\nI(Theta;Y|x)" + (" *" if objective == "hypothesis" else ""),
        justify="right",
        width=14,
    )
    table.add_column(
        "Class EIG\nI(C;Y|x)" + (" *" if objective == "class" else ""),
        justify="right",
        width=14,
    )

    for idx, sc in enumerate(scored_candidates):
        is_winner = idx == winning_index
        marker = "[bold green]WIN[/bold green]" if is_winner else str(idx + 1)
        opts_lines = "\n".join(
            f"  [dim]{b}:[/dim] {sc.candidate.options[b]}" for b in ANSWER_BUCKETS
        )
        q_text = (
            f"[bold green]{sc.candidate.question}[/bold green]\n{opts_lines}"
            if is_winner
            else f"[bold]{sc.candidate.question}[/bold]\n{opts_lines}"
        )
        hyp_str = (
            f"[bold green]{sc.eig_hypothesis:.4f}[/bold green]"
            if (is_winner and objective == "hypothesis")
            else f"{sc.eig_hypothesis:.4f}"
        )
        cls_str = (
            f"[bold green]{sc.eig_class:.4f}[/bold green]"
            if (is_winner and objective == "class")
            else f"{sc.eig_class:.4f}"
        )
        table.add_row(marker, q_text, hyp_str, cls_str)

    console.print(table)


def _print_likelihood_matrix(
    console: Console,
    turn: int,
    hypotheses: list[Hypothesis],
    priors_before: list[float],
    winning_question: str,
    likelihood_matrix: list[list[float]],
    observed_bucket: str,
) -> None:
    table = Table(
        title=f"Turn {turn}: Winning Question Likelihood Matrix P(y | theta, x)",
        caption=f"Query sent to retriever: {winning_question}",
        box=box.SIMPLE_HEAVY,
    )
    table.add_column("ID", style="bold", no_wrap=True)
    table.add_column("Verdict Class", max_width=24)
    table.add_column("Prior", justify="right", no_wrap=True)
    for b in ANSWER_BUCKETS:
        header = f"[bold green]P({b})*[/bold green]" if b == observed_bucket else f"P({b})"
        table.add_column(header, justify="right", no_wrap=True)

    for hyp, prior, row in zip(hypotheses, priors_before, likelihood_matrix):
        cells = []
        for b, val in zip(ANSWER_BUCKETS, row):
            cell = f"{val:.3f}"
            if b == observed_bucket:
                cell = f"[bold green]{cell}[/bold green]"
            cells.append(cell)
        table.add_row(
            hyp.id,
            _styled_class(hyp.verdict_class),
            f"{prior:.4f}",
            *cells,
        )
    console.print(table)


def _print_evidence_and_update(
    console: Console,
    record: TurnRecord,
) -> None:
    p = record.retrieved_passage
    m = record.mapped_answer
    prob_str = "  ".join(
        f"{b}={m.bucket_probs.get(b, 0.0):.2f}" for b in ANSWER_BUCKETS
    )

    evidence_body = (
        f"[bold]Query Sent (NL only):[/bold] {record.winning_question.question}\n"
        f"[bold]Retrieved Doc:[/bold] \\[{p.doc_id}] {p.title} ([dim]{p.source}[/dim], BM25={p.score:.3f})\n"
        f"[bold]Passage:[/bold] {p.text}\n\n"
        f"[bold]Mapped Bucket:[/bold] [bold green]{m.bucket}[/bold green] "
        f"([dim]{record.winning_question.options[m.bucket]}[/dim])\n"
        f"[bold]Mapper Distribution:[/bold] {prob_str}\n"
        f"[bold]Extracted Answer:[/bold] {m.extracted_answer}"
    )
    console.print(
        Panel(
            evidence_body,
            title=f"Turn {record.turn}: Retrieval & Bucket Mapping",
            border_style="cyan",
        )
    )

    post_table = Table(
        title=f"Turn {record.turn}: Verdict Class Posterior Update (Bayes' Rule on Bucket {m.bucket})",
        box=box.ROUNDED,
    )
    post_table.add_column("Verdict Class", width=36)
    post_table.add_column("Before", justify="right", width=10)
    post_table.add_column("After", justify="right", width=10)
    post_table.add_column("Delta", justify="right", width=10)

    for cls in VERDICT_CLASSES:
        before = record.class_posteriors_before.get(cls, 0.0)
        after = record.class_posteriors_after.get(cls, 0.0)
        delta = after - before
        delta_style = "green" if delta > 1e-4 else ("red" if delta < -1e-4 else "dim")
        post_table.add_row(
            _styled_class(cls),
            f"{before:.4f}",
            f"[bold]{after:.4f}[/bold]",
            f"[{delta_style}]{delta:+.4f}[/{delta_style}]",
        )
    console.print(post_table)


def _print_final_summary(console: Console, result: VerificationResult) -> None:
    verdict_style = CLASS_STYLES.get(result.predicted_verdict, "white")
    verdict_body = (
        f"[bold]Predicted Verdict:[/bold] [bold {verdict_style}]{result.predicted_verdict}[/bold {verdict_style}]\n"
        f"[bold]Confidence:[/bold] {result.confidence:.4f}\n"
        f"[bold]Stop Reason:[/bold] {result.stopped_reason}\n"
        f"[bold]Turns Executed:[/bold] {len(result.turns)}"
    )
    console.print(
        Panel(
            verdict_body,
            title="[bold white]Final Fact-Checking Verdict[/bold white]",
            border_style=verdict_style,
            expand=False,
        )
    )

    qa_table = Table(
        title="Full Investigative Q+A Trace",
        box=box.ROUNDED,
        show_lines=True,
    )
    qa_table.add_column("Turn", justify="center", width=6)
    qa_table.add_column("Winning Question", ratio=1)
    qa_table.add_column("Bucket", justify="center", width=8)
    qa_table.add_column("Extracted Answer", ratio=1)
    qa_table.add_column("Top Class Posterior", justify="right", width=26)

    for rec in result.turns:
        if rec.class_posteriors_after:
            top_cls, top_p = max(rec.class_posteriors_after.items(), key=lambda kv: kv[1])
            post_str = f"{top_cls} ({top_p:.3f})"
        else:
            post_str = "N/A (free-form)"
        qa_table.add_row(
            str(rec.turn),
            rec.winning_question.question,
            f"[bold green]{rec.mapped_answer.bucket}[/bold green]",
            rec.mapped_answer.extracted_answer,
            post_str,
        )
    console.print(qa_table)


def run_freeform_verification(
    claim: str,
    claim_date: str,
    llm_client: BaseLLMClient,
    retriever: BaseRetriever,
    confidence_threshold: float = 0.85,
    max_turns: int = 4,
    console: Console | None = None,
    mock: bool = False,
) -> VerificationResult:
    """Run an unconstrained free-form LLM fact-checking baseline (no hypotheses, buckets, or BED)."""
    model_name = getattr(llm_client, "model", None)
    if console is not None:
        _print_header(
            console=console,
            claim=claim,
            claim_date=claim_date,
            objective="free",
            mock=mock,
            threshold=confidence_threshold,
            max_turns=max_turns,
            model_name=model_name,
        )

    qa_history: list[tuple[str, str]] = []
    turns: list[TurnRecord] = []
    predicted_verdict: VerdictClass = "Not Enough Evidence"
    confidence = 0.0
    stopped_reason = f"Reached max turns ({max_turns})"

    for turn in range(1, max_turns + 1):
        decision = llm_client.freeform_step(
            claim=claim,
            claim_date=claim_date,
            qa_history=qa_history,
            turn=turn,
            max_turns=max_turns,
            force_verdict=False,
        )

        # If the model chooses to stop early (after gathering at least 1 piece of evidence).
        if decision.action == "verdict" and qa_history:
            predicted_verdict = decision.verdict or "Not Enough Evidence"
            confidence = decision.confidence
            stopped_reason = (
                f"LLM stopped freely before Turn {turn} "
                f"(self-reported conf={confidence:.2f}): {decision.rationale}"
            )
            break

        question = decision.question or f"What authoritative evidence checks: {claim}"
        passages = retriever.retrieve(question, top_k=1)
        if not passages:
            raise RuntimeError("Retriever returned no passages.")
        top_passage = passages[0]
        extracted = llm_client.freeform_extract(question=question, passage=top_passage.text)

        dummy_cand = CandidateQuestion(
            question=question,
            options={"A": "-", "B": "-", "C": "-", "D": OPTION_D_TEXT},
        )
        mapped = MappedAnswer(
            bucket="-",
            bucket_probs={},
            extracted_answer=extracted,
            rationale=decision.rationale,
        )
        record = TurnRecord(
            turn=turn,
            winning_question=dummy_cand,
            retrieved_passage=top_passage,
            mapped_answer=mapped,
        )
        turns.append(record)
        qa_history.append((question, extracted))

        if console is not None:
            console.rule(f"[bold blue]Turn {turn} (Free-Form)[/bold blue]")
            body = (
                f"[bold]Free Question:[/bold] {question}\n"
                f"[bold]Rationale:[/bold] [dim]{decision.rationale or '—'}[/dim]\n"
                f"[bold]Retrieved Doc:[/bold] \\[{top_passage.doc_id}] {top_passage.title} "
                f"([dim]{top_passage.source}[/dim], BM25={top_passage.score:.3f})\n"
                f"[bold]Passage:[/bold] {top_passage.text}\n\n"
                f"[bold]Extracted Answer:[/bold] {extracted}"
            )
            console.print(
                Panel(
                    body,
                    title=f"Turn {turn}: Unconstrained Search & Answer",
                    border_style="cyan",
                )
            )
    else:
        # Exhausted max_turns without stopping early: request forced final verdict.
        final_decision = llm_client.freeform_step(
            claim=claim,
            claim_date=claim_date,
            qa_history=qa_history,
            turn=max_turns + 1,
            max_turns=max_turns,
            force_verdict=True,
        )
        predicted_verdict = final_decision.verdict or "Not Enough Evidence"
        confidence = final_decision.confidence
        stopped_reason = (
            f"Reached max turns ({max_turns}); LLM verdict: {final_decision.rationale}"
        )

    result = VerificationResult(
        claim=claim,
        claim_date=claim_date,
        objective="free",
        predicted_verdict=predicted_verdict,
        confidence=confidence,
        stopped_reason=stopped_reason,
        turns=turns,
    )

    if console is not None:
        console.rule("[bold white]Summary[/bold white]")
        _print_final_summary(console, result)

    return result


def run_verification(
    claim: str,
    claim_date: str,
    llm_client: BaseLLMClient,
    retriever: BaseRetriever,
    objective: ObjectiveType = "class",
    confidence_threshold: float = 0.85,
    max_turns: int = 4,
    num_candidates: int = 5,
    proposer_temperature: float = 1.3,
    console: Console | None = None,
    mock: bool = False,
    precomputed_hypotheses: list[Hypothesis] | None = None,
    oracle_miss: float = 0.0,
    oracle_eps: float = 0.0,
) -> VerificationResult:
    """Run the full Class-Stratified BED-LLM fact-checking loop (or free-form baseline)."""
    if objective == "free":
        return run_freeform_verification(
            claim=claim,
            claim_date=claim_date,
            llm_client=llm_client,
            retriever=retriever,
            confidence_threshold=confidence_threshold,
            max_turns=max_turns,
            console=console,
            mock=mock,
        )

    model_name = getattr(llm_client, "model", None)
    logprob_temp = float(getattr(llm_client, "logprob_temperature", 1.0))
    if console is not None:
        _print_header(
            console=console,
            claim=claim,
            claim_date=claim_date,
            objective=objective,
            mock=mock,
            threshold=confidence_threshold,
            max_turns=max_turns,
            model_name=model_name,
            oracle_miss=oracle_miss,
            oracle_eps=oracle_eps,
            logprob_temp=logprob_temp,
        )

    # Turn 0: Generate class-stratified hypotheses and initialize equal class priors (0.25 each).
    hypotheses = (
        [h.model_copy() for h in precomputed_hypotheses]
        if precomputed_hypotheses is not None
        else llm_client.generate_hypotheses(claim=claim, claim_date=claim_date)
    )
    classes = [h.verdict_class for h in hypotheses]
    priors = normalize_class_priors(hypotheses)
    initial_priors = priors.tolist()
    class_posteriors = marginalize_class_posteriors(priors, classes)

    if console is not None:
        _print_turn_zero(console, hypotheses, priors, class_posteriors)

    qa_history: list[tuple[str, str]] = []
    turns: list[TurnRecord] = []
    stopped_reason = f"Reached max turns ({max_turns})"

    for turn in range(1, max_turns + 1):
        # 1. Propose candidate questions conditioned only on claim + Q&A history.
        # Baseline mode proposes a single question (no candidate reranking via EIG).
        turn_m = 1 if objective == "baseline" else num_candidates
        turn_temp = 0.7 if objective == "baseline" else proposer_temperature
        candidates = llm_client.propose_candidates(
            claim=claim,
            claim_date=claim_date,
            qa_history=qa_history,
            num_candidates=turn_m,
            temperature=turn_temp,
        )

        # 2. Score every candidate using both EIG objectives from (optionally noisy) likelihoods.
        scored_candidates: list[ScoredCandidate] = []
        for cand in candidates:
            raw_lik_mat = llm_client.score_likelihood_matrix(hypotheses, cand)
            lik_mat = apply_oracle_noise(
                raw_lik_mat,
                p_miss=oracle_miss,
                epsilon=oracle_eps,
            )
            eig_hyp = compute_eig_hypothesis(priors, lik_mat)
            eig_cls = compute_eig_class_marginalized(priors, classes, lik_mat)
            scored_candidates.append(
                ScoredCandidate(
                    candidate=cand,
                    eig_hypothesis=eig_hyp,
                    eig_class=eig_cls,
                    likelihood_matrix=lik_mat.tolist(),
                )
            )

        # 3. Select the winning question according to the requested objective.
        if objective == "class":
            winning_idx = max(
                range(len(scored_candidates)),
                key=lambda i: (scored_candidates[i].eig_class, scored_candidates[i].eig_hypothesis),
            )
        elif objective == "hypothesis":
            winning_idx = max(
                range(len(scored_candidates)),
                key=lambda i: (scored_candidates[i].eig_hypothesis, scored_candidates[i].eig_class),
            )
        else:
            winning_idx = 0

        winner = scored_candidates[winning_idx]
        winning_lik_mat = np.asarray(winner.likelihood_matrix, dtype=np.float64)

        # 4. Send ONLY the winning natural-language question to the retriever.
        passages = retriever.retrieve(winner.candidate.question, top_k=1)
        if not passages:
            raise RuntimeError("Retriever returned no passages.")
        top_passage = passages[0]

        # 5. Map the retrieved passage back to A/B/C/D and update posteriors via Bayes' rule.
        mapped = llm_client.map_answer(
            question=winner.candidate.question,
            options=winner.candidate.options,
            passage=top_passage.text,
        )

        priors_before = priors.tolist()
        class_before = dict(class_posteriors)

        bucket_idx = ANSWER_BUCKETS.index(mapped.bucket)
        likelihood_col = winning_lik_mat[:, bucket_idx]
        priors = bayes_update(priors, likelihood_col)
        class_posteriors = marginalize_class_posteriors(priors, classes)

        record = TurnRecord(
            turn=turn,
            scored_candidates=scored_candidates,
            winning_index=winning_idx,
            winning_question=winner.candidate,
            winning_likelihood_matrix=winner.likelihood_matrix,
            retrieved_passage=top_passage,
            mapped_answer=mapped,
            hypothesis_priors_before=priors_before,
            hypothesis_posteriors_after=priors.tolist(),
            class_posteriors_before=class_before,
            class_posteriors_after=dict(class_posteriors),
        )
        turns.append(record)
        qa_history.append((winner.candidate.question, mapped.extracted_answer))

        if console is not None:
            console.rule(f"[bold blue]Turn {turn}[/bold blue]")
            _print_candidates_table(console, turn, scored_candidates, winning_idx, objective)
            _print_likelihood_matrix(
                console=console,
                turn=turn,
                hypotheses=hypotheses,
                priors_before=priors_before,
                winning_question=winner.candidate.question,
                likelihood_matrix=winner.likelihood_matrix,
                observed_bucket=mapped.bucket,
            )
            _print_evidence_and_update(console, record)

        # 6. Check stopping condition.
        best_class, best_prob = max(class_posteriors.items(), key=lambda kv: kv[1])
        if best_prob >= confidence_threshold:
            stopped_reason = (
                f"Class '{best_class}' crossed confidence threshold "
                f"({best_prob:.4f} >= {confidence_threshold:.2f}) at Turn {turn}"
            )
            break

    predicted_verdict_str, confidence = max(class_posteriors.items(), key=lambda kv: kv[1])
    predicted_verdict: VerdictClass = predicted_verdict_str  # type: ignore[assignment]

    result = VerificationResult(
        claim=claim,
        claim_date=claim_date,
        objective=objective,
        predicted_verdict=predicted_verdict,
        confidence=confidence,
        stopped_reason=stopped_reason,
        hypotheses=hypotheses,
        initial_priors=initial_priors,
        final_hypothesis_posteriors=priors.tolist(),
        final_class_posteriors=class_posteriors,
        turns=turns,
    )

    if console is not None:
        console.rule("[bold white]Summary[/bold white]")
        _print_final_summary(console, result)

    return result


def _print_comparison_table(console: Console, results: list[VerificationResult]) -> None:
    table = Table(
        title="Side-by-Side Comparison: Class BED vs. Hypothesis BED vs. Bucketed Baseline vs. Free-Form",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("Method", style="bold", no_wrap=True)
    table.add_column("Verdict", max_width=22)
    table.add_column("Conf", justify="right", no_wrap=True)
    table.add_column("T", justify="center", no_wrap=True)
    table.add_column("ClsEIG", justify="right", no_wrap=True)
    table.add_column("HypEIG", justify="right", no_wrap=True)
    table.add_column("Docs Retrieved", ratio=1)

    for res in results:
        if res.objective == "free":
            cls_str = "-"
            hyp_str = "-"
            docs = " -> ".join(t.retrieved_passage.doc_id for t in res.turns)
        else:
            chosen = [t.scored_candidates[t.winning_index] for t in res.turns]
            avg_cls = float(np.mean([c.eig_class for c in chosen])) if chosen else 0.0
            avg_hyp = float(np.mean([c.eig_hypothesis for c in chosen])) if chosen else 0.0
            cls_str = f"{avg_cls:.3f}"
            hyp_str = f"{avg_hyp:.3f}"
            docs = " -> ".join(
                f"{t.retrieved_passage.doc_id}({t.mapped_answer.bucket})" for t in res.turns
            )
        table.add_row(
            res.objective,
            _styled_class(res.predicted_verdict),
            f"{res.confidence:.3f}",
            str(len(res.turns)),
            cls_str,
            hyp_str,
            docs,
        )
    console.print(table)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Class-Stratified Bayesian Experimental Design (BED-LLM) Fact-Checking Loop"
    )
    parser.add_argument(
        "--claim",
        type=str,
        default=DEFAULT_CLAIM,
        help="Factual claim to verify.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=DEFAULT_CLAIM_DATE,
        help="Claim date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["hypothesis", "class", "baseline", "free"],
        default="class",
        help="Objective: 'class', 'hypothesis', 'baseline' (bucketed no-EIG), or 'free' (unconstrained LLM).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run 'class', 'hypothesis', 'baseline', and 'free' and print a side-by-side comparison table.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override OPENAI_MODEL from .env (e.g., qwen/qwen3-vl-8b-instruct).",
    )
    parser.add_argument(
        "--oracle-miss",
        type=float,
        default=None,
        help="Oracle retrieval-miss probability mixed into Bucket D (default: 0.12 live, 0.0 mock).",
    )
    parser.add_argument(
        "--oracle-eps",
        type=float,
        default=None,
        help="Uniform mapper confusion noise epsilon over A/B/C/D (default: 0.04 live, 0.0 mock).",
    )
    parser.add_argument(
        "--logprob-temp",
        type=float,
        default=None,
        help="Temperature scaling applied to A/B/C/D token logprobs (default: 2.0 live, 1.0 mock).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Verdict class posterior threshold to stop early (default: 0.85).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=4,
        help="Maximum number of investigative turns T (default: 4).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=5,
        help="Number of candidate questions M proposed per turn (default: 5).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.3,
        help="Sampling temperature for candidate question proposer (default: 1.3).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic hardcoded mock LLM outputs (no API key needed).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()

    oracle_miss = args.oracle_miss if args.oracle_miss is not None else (0.0 if args.mock else 0.12)
    oracle_eps = args.oracle_eps if args.oracle_eps is not None else (0.0 if args.mock else 0.04)
    logprob_temp = (
        args.logprob_temp if args.logprob_temp is not None else (1.0 if args.mock else 2.0)
    )

    llm_client: BaseLLMClient = (
        MockLLMClient()
        if args.mock
        else OpenAILLMClient(model=args.model, logprob_temperature=logprob_temp)
    )
    retriever: BaseRetriever = BM25ToyRetriever()

    if args.compare:
        shared_hyps = llm_client.generate_hypotheses(claim=args.claim, claim_date=args.date)
        results: list[VerificationResult] = []
        for obj in ("class", "hypothesis", "baseline", "free"):
            console.rule(f"[bold magenta]Running Objective: {obj.upper()}[/bold magenta]")
            res = run_verification(
                claim=args.claim,
                claim_date=args.date,
                llm_client=llm_client,
                retriever=retriever,
                objective=obj,
                confidence_threshold=args.threshold,
                max_turns=args.max_turns,
                num_candidates=args.num_candidates,
                proposer_temperature=args.temperature,
                console=console,
                mock=args.mock,
                precomputed_hypotheses=shared_hyps,
                oracle_miss=oracle_miss,
                oracle_eps=oracle_eps,
            )
            results.append(res)
        console.rule("[bold white]Comparison Summary[/bold white]")
        _print_comparison_table(console, results)
        return

    run_verification(
        claim=args.claim,
        claim_date=args.date,
        llm_client=llm_client,
        retriever=retriever,
        objective=args.objective,
        confidence_threshold=args.threshold,
        max_turns=args.max_turns,
        num_candidates=args.num_candidates,
        proposer_temperature=args.temperature,
        console=console,
        mock=args.mock,
        oracle_miss=oracle_miss,
        oracle_eps=oracle_eps,
    )


if __name__ == "__main__":
    main()
