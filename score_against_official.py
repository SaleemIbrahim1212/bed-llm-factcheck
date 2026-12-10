"""Score our methods head-to-head against the official AVeriTeC Shared-Task Baseline.

Uses the exact official `AVeriTeCEvaluator` (Hungarian METEOR over Q-only, Q+A, and
AVeriTeC Veracity Score @ 0.20 / 0.25 / 0.30, plus Accuracy and Macro-F1) downloaded from
https://huggingface.co/chenxwh/AVeriTeC/blob/main/src/prediction/evaluate_veracity.py.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table
import nltk

_LOCAL_NLTK = Path(__file__).resolve().parent / ".nltk_data"
nltk.data.path.insert(0, str(_LOCAL_NLTK))

from official_averitec_scorer import AVeriTeCEvaluator

DEV_JSON_URL = "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data/dev.json"
OFFICIAL_BASE_URL = (
    "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data_store/dev_veracity_prediction.json"
)


def _ensure_nltk_resources() -> None:
    for res_path, pkg in (
        ("tokenizers/punkt_tab/english/", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
    ):
        try:
            nltk.data.find(res_path)
        except LookupError:
            _LOCAL_NLTK.mkdir(parents=True, exist_ok=True)
            nltk.download(pkg, download_dir=str(_LOCAL_NLTK), quiet=True)


def _ensure_file(path: Path, url: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)

_PASSAGE_LINE_RE = re.compile(r"^- \[[^|]+\|\s*([^|]+)\|\s*score=[^\]]+\]\s*(.*)$")


def _extract_qa_evidence(record: dict[str, Any], max_per_turn: int = 1) -> list[dict[str, str]]:
    """Convert our JSONL turn records into official AVeriTeC `evidence` [{question, answer, url}]."""
    evidence: list[dict[str, str]] = []
    for turn in record.get("turns") or []:
        question = str(turn.get("question", "")).strip()
        lines = [
            ln.strip()
            for ln in str(turn.get("passages_text", "")).splitlines()
            if ln.strip()
        ]
        added = 0
        for ln in lines:
            m = _PASSAGE_LINE_RE.match(ln)
            if m:
                url = m.group(1).strip()
                text = m.group(2).strip()
            else:
                url = (turn.get("urls") or [""])[0]
                text = ln
            # Keep answer concise (~first 2 sentences, matching AVeriTeC answer lengths)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            short_ans = " ".join(sentences[:2]) if sentences else text[:300]
            evidence.append({"question": question, "answer": short_ans, "url": url})
            added += 1
            if added >= max_per_turn:
                break
    return evidence


def evaluate_predictions(
    evaluator: AVeriTeCEvaluator,
    preds: list[dict[str, Any]],
    targets: list[dict[str, Any]],
) -> dict[str, float]:
    q_only = float(evaluator.evaluate_questions_only(preds, targets))
    q_and_a = float(evaluator.evaluate_questions_and_answers(preds, targets))
    veracity = evaluator.evaluate_veracity(preds, targets)
    av_scores = evaluator.evaluate_averitec_score(preds, targets)
    levels = evaluator.averitec_reporting_levels
    by_level = {lvl: float(sc) for lvl, sc in zip(levels, av_scores)}

    return {
        "n": len(targets),
        "acc": float(veracity["acc"]),
        "macro_f1": float(veracity["macro"]),
        "q_only": q_only,
        "q_and_a": q_and_a,
        "av_020": by_level[0.2],
        "av_025": by_level[0.25],
        "av_030": by_level[0.3],
        "f1_supported": float(veracity["Supported"]),
        "f1_refuted": float(veracity["Refuted"]),
        "f1_conflicting": float(veracity["Conflicting Evidence/Cherrypicking"]),
        "f1_nei": float(veracity["Not Enough Evidence"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score JSONL eval against official AVeriTeC baseline.")
    parser.add_argument(
        "--eval-jsonl",
        type=str,
        default="results/averitec_real_dev12_llama31_8b.jsonl",
    )
    parser.add_argument(
        "--dev-json",
        type=str,
        default="data/averitec_dev/dev.json",
    )
    parser.add_argument(
        "--official-baseline",
        type=str,
        default="data/averitec_dev/official_baseline_dev_pred.json",
    )
    parser.add_argument(
        "--max-evidence-per-turn",
        type=int,
        default=2,
        help="How many top retrieved passages per turn to convert into QA pairs (default: 2 -> up to 4 QA pairs).",
    )
    parser.add_argument(
        "--include-full-500",
        action="store_true",
        help="Also score the official baseline on all 500 dev claims as a reference sanity check.",
    )
    args = parser.parse_args()

    console = Console(width=120)
    _ensure_nltk_resources()
    _ensure_file(Path(args.dev_json), DEV_JSON_URL)
    _ensure_file(Path(args.official_baseline), OFFICIAL_BASE_URL)
    evaluator = AVeriTeCEvaluator(metric="meteor")

    full_dev = json.loads(Path(args.dev_json).read_text(encoding="utf-8"))
    official_base = json.loads(Path(args.official_baseline).read_text(encoding="utf-8"))
    official_by_id = {int(item["claim_id"]): item for item in official_base}

    # Group our JSONL predictions by method
    by_method: dict[str, dict[int, dict[str, Any]]] = {}
    for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        by_method.setdefault(rec["method"], {})[int(rec["claim_id"])] = rec

    # Determine common claim_ids evaluated across all methods
    claim_ids = sorted(set.intersection(*(set(m.keys()) for m in by_method.values())))
    targets = [full_dev[cid] for cid in claim_ids]

    rows: list[tuple[str, dict[str, float]]] = []

    if args.include_full_500:
        official_500 = [official_by_id[i] for i in range(len(full_dev))]
        rows.append(("Official BLOOM-7b (All 500 dev)", evaluate_predictions(evaluator, official_500, full_dev)))

    # Official baseline on the EXACT SAME claim slice
    official_slice = [official_by_id[cid] for cid in claim_ids]
    rows.append((f"Official BLOOM-7b (Same {len(claim_ids)})", evaluate_predictions(evaluator, official_slice, targets)))

    # Our methods on the EXACT SAME claim slice
    for method in ("bed_select", "free", "class_aware_free"):
        if method not in by_method:
            continue
        preds = []
        for cid in claim_ids:
            rec = by_method[method][cid]
            preds.append(
                {
                    "claim_id": cid,
                    "claim": rec["claim"],
                    "pred_label": rec["predicted_label"],
                    "evidence": _extract_qa_evidence(rec, max_per_turn=args.max_evidence_per_turn),
                }
            )
        rows.append((f"Ours: {method}", evaluate_predictions(evaluator, preds, targets)))

    table = Table(
        title=f"Official AVeriTeC Scorer Comparison (Hungarian METEOR, N={len(claim_ids)} dev claims)",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("System", style="bold", no_wrap=True)
    table.add_column("Acc", justify="right", no_wrap=True)
    table.add_column("Macro-F1", justify="right", no_wrap=True)
    table.add_column("Q-Only", justify="right", no_wrap=True)
    table.add_column("Q+A", justify="right", no_wrap=True)
    table.add_column("AV@0.20", justify="right", no_wrap=True)
    table.add_column("AV@0.25*", justify="right", no_wrap=True)
    table.add_column("AV@0.30", justify="right", no_wrap=True)

    for name, m in rows:
        table.add_row(
            name,
            f"{m['acc'] * 100:.1f}%",
            f"{m['macro_f1']:.3f}",
            f"{m['q_only']:.3f}",
            f"{m['q_and_a']:.3f}",
            f"{m['av_020']:.3f}",
            f"[bold]{m['av_025']:.3f}[/bold]",
            f"{m['av_030']:.3f}",
        )
    console.print(table)
    console.print("[dim]* AV@0.25 is the official FEVER / AVeriTeC Shared-Task headline metric (veracity accuracy gated by Hungarian METEOR Q+A > 0.25).[/dim]")


if __name__ == "__main__":
    main()
