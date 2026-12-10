"""Prompts for the Class-Stratified BED-LLM Fact-Checking Loop."""

from __future__ import annotations

from models import OPTION_D_TEXT, VerdictClass

# Number of hypotheses generated per AVeriTeC verdict class (Total K = 8).
CLASS_HYPOTHESIS_COUNTS: dict[VerdictClass, int] = {
    "Supported": 2,
    "Refuted": 3,
    "Conflicting Evidence/Cherrypicking": 2,
    "Not Enough Evidence": 1,
}

CLASS_ID_PREFIX: dict[VerdictClass, str] = {
    "Supported": "S",
    "Refuted": "R",
    "Conflicting Evidence/Cherrypicking": "C",
    "Not Enough Evidence": "N",
}

HYPOTHESIS_SYSTEM_PROMPT = (
    "You are an expert investigative fact-checker designing concrete, mutually distinct, "
    "empirically testable world-state hypotheses. Return strictly valid JSON."
)

PROMPT_SUPPORTED = """\
Claim: "{claim}"
Claim Date: {claim_date}

Generate exactly {count} concrete, testable world-state hypotheses under which this claim is SUPPORTED.
Requirements:
- Each hypothesis must describe a specific factual world state in which the claim holds under standard, mainstream definitions and authoritative datasets with NO major counter-evidence.
- Make the {count} hypotheses distinct in which authoritative measurement/definition confirms the claim (e.g., trade value vs. trade volume, or recent international data vs. consistent multi-year rankings).
- Do NOT mention verdict labels inside the description.

Return a JSON object with this exact schema:
{{
  "hypotheses": [
    {{"description": "..."}}
  ]
}}
"""

PROMPT_REFUTED = """\
Claim: "{claim}"
Claim Date: {claim_date}

Generate exactly {count} concrete, testable world-state hypotheses under which this claim is REFUTED.
Requirements:
- Cover {count} distinct failure modes:
  1. Wrong rank or quantitative value under standard authoritative data.
  2. Category or benchmark error (e.g., confusing a subcategory, unit, or definition with the claimed global benchmark).
  3. Documented myth, misquoted factoid, or severely outdated statistic that fails under current data.
- Each hypothesis must be concrete and empirically verifiable.
- Do NOT mention verdict labels inside the description.

Return a JSON object with this exact schema:
{{
  "hypotheses": [
    {{"description": "..."}}
  ]
}}
"""

PROMPT_CONFLICTING = """\
Claim: "{claim}"
Claim Date: {claim_date}

Generate exactly {count} concrete, testable world-state hypotheses under which the verdict is CONFLICTING EVIDENCE/CHERRYPICKING.
Requirements:
- Each hypothesis MUST explicitly state BOTH:
  (a) a narrow, older, or cherry-picked angle/subset/definition under which the claim genuinely appears true, AND
  (b) the broader, standard, or current authoritative fact that directly contradicts the unqualified claim.
- Make the {count} hypotheses cover distinct cherry-picking mechanisms (e.g., restricted geographic/country subset vs. narrow time window or metric).
- Do NOT mention verdict labels inside the description.

Return a JSON object with this exact schema:
{{
  "hypotheses": [
    {{"description": "..."}}
  ]
}}
"""

PROMPT_NOT_ENOUGH_EVIDENCE = """\
Claim: "{claim}"
Claim Date: {claim_date}

Generate exactly {count} concrete epistemic world-state hypothesis under which the verdict is NOT ENOUGH EVIDENCE.
Requirements:
- Describe a realistic epistemic barrier: authoritative datasets are missing, proprietary/unreleased, non-standardized, or use incompatible definitions such that no reliable comparison can verify or refute the claim as of {claim_date}.
- Do NOT mention verdict labels inside the description.

Return a JSON object with this exact schema:
{{
  "hypotheses": [
    {{"description": "..."}}
  ]
}}
"""

CLASS_HYPOTHESIS_PROMPTS: dict[VerdictClass, str] = {
    "Supported": PROMPT_SUPPORTED,
    "Refuted": PROMPT_REFUTED,
    "Conflicting Evidence/Cherrypicking": PROMPT_CONFLICTING,
    "Not Enough Evidence": PROMPT_NOT_ENOUGH_EVIDENCE,
}


def build_hypothesis_prompt(
    verdict_class: VerdictClass,
    claim: str,
    claim_date: str,
    count: int | None = None,
) -> str:
    """Format the class-specific hypothesis generation prompt."""
    k = count if count is not None else CLASS_HYPOTHESIS_COUNTS[verdict_class]
    template = CLASS_HYPOTHESIS_PROMPTS[verdict_class]
    return template.format(claim=claim, claim_date=claim_date, count=k)


CANDIDATE_PROPOSER_SYSTEM_PROMPT = (
    "You are an investigative journalist and fact-checker proposing a single, high-value, "
    "non-redundant web search question paired with four mutually exclusive discrete answer buckets "
    "(A, B, C, D). Return strictly valid JSON."
)

CANDIDATE_PROPOSER_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}

Previous Q&A History:
{qa_history_block}

Propose ONE new natural-language search question that will help verify, refute, or contextualize the claim without repeating any previously answered question.
Also define 4 mutually exclusive, collectively exhaustive discrete answer buckets (A, B, C, D):
- Options A, B, and C should represent concrete, distinct, factual outcomes a retrieved authoritative source could report.
- Option D MUST be literally: "{option_d}"

Return a JSON object with this exact schema:
{{
  "question": "A clear, standalone natural-language search question",
  "options": {{
    "A": "...",
    "B": "...",
    "C": "...",
    "D": "{option_d}"
  }}
}}
"""


def format_qa_history(qa_history: list[tuple[str, str]]) -> str:
    """Format prior (question, extracted_answer) turns for the proposer prompt."""
    if not qa_history:
        return "(None yet — this is the first investigative turn.)"
    lines = []
    for idx, (q, ans) in enumerate(qa_history, start=1):
        lines.append(f"Q{idx}: {q}\nA{idx}: {ans}")
    return "\n\n".join(lines)


def build_candidate_proposer_prompt(
    claim: str,
    claim_date: str,
    qa_history: list[tuple[str, str]],
) -> str:
    """Build the unconstrained candidate question proposer prompt."""
    return CANDIDATE_PROPOSER_TEMPLATE.format(
        claim=claim,
        claim_date=claim_date,
        qa_history_block=format_qa_history(qa_history),
        option_d=OPTION_D_TEXT,
    )


LIKELIHOOD_SYSTEM_PROMPT = (
    "You are predicting what an authoritative search result will answer under a specific "
    "assumed world state. Reply with ONLY a single uppercase letter: A, B, C, or D."
)

LIKELIHOOD_TEMPLATE = """\
Assumed True World-State Hypothesis:
{hypothesis}

Investigative Question:
{question}

Discrete Answer Buckets:
A: {opt_a}
B: {opt_b}
C: {opt_c}
D: {opt_d}

If the assumed world-state hypothesis above is TRUE, which single answer bucket (A, B, C, or D) would an authoritative retrieved passage most likely support?
Respond with ONLY one letter: A, B, C, or D.
"""


def build_likelihood_prompt(
    hypothesis_description: str,
    question: str,
    options: dict[str, str],
) -> str:
    """Build the single-letter likelihood evaluation prompt for p(y | theta, x)."""
    return LIKELIHOOD_TEMPLATE.format(
        hypothesis=hypothesis_description,
        question=question,
        opt_a=options["A"],
        opt_b=options["B"],
        opt_c=options["C"],
        opt_d=options["D"],
    )


ANSWER_MAPPER_SYSTEM_PROMPT = (
    "You map a retrieved evidence passage onto discrete answer buckets (A, B, C, D) "
    "for a specific investigative question and extract a concise factual answer. "
    "Return strictly valid JSON."
)

ANSWER_MAPPER_TEMPLATE = """\
Investigative Question:
{question}

Discrete Answer Buckets:
A: {opt_a}
B: {opt_b}
C: {opt_c}
D: {opt_d}

Retrieved Passage:
{passage}

Map the retrieved passage to the discrete answer buckets above.
- Choose the single best-matching bucket ("A", "B", "C", or "D"). Use "D" if the passage does not answer the question or lacks comparable data.
- Provide a calibrated probability distribution over A, B, C, and D summing to 1.0 reflecting how well the passage supports each bucket.
- Extract a concise 1-2 sentence factual answer grounded strictly in the passage.

Return a JSON object with this exact schema:
{{
  "bucket": "A",
  "bucket_probs": {{"A": 0.9, "B": 0.05, "C": 0.03, "D": 0.02}},
  "extracted_answer": "...",
  "rationale": "..."
}}
"""


def build_answer_mapper_prompt(
    question: str,
    options: dict[str, str],
    passage: str,
) -> str:
    """Build the retrieved-passage-to-bucket mapper prompt."""
    return ANSWER_MAPPER_TEMPLATE.format(
        question=question,
        opt_a=options["A"],
        opt_b=options["B"],
        opt_c=options["C"],
        opt_d=options["D"],
        passage=passage,
    )


FREEFORM_SYSTEM_PROMPT = (
    "You are an investigative fact-checker verifying a claim using iterative web search. "
    "You may freely ask any natural-language search question you think is most helpful, "
    "or render a final AVeriTeC verdict when you have enough evidence. Return strictly valid JSON."
)

FREEFORM_STEP_TEMPLATE = """\
Claim: "{claim}"
Claim Date: {claim_date}
Turn: {turn} of {max_turns}

Evidence Gathered So Far:
{qa_history_block}

{instruction}

Allowed verdict labels:
- "Supported"
- "Refuted"
- "Conflicting Evidence/Cherrypicking"
- "Not Enough Evidence"

Return a JSON object with this exact schema:
{{
  "action": "ask" | "verdict",
  "question": "A standalone natural-language search question (required if action is 'ask')",
  "verdict": "One of the 4 allowed verdict labels (required if action is 'verdict')",
  "confidence": 0.0,
  "rationale": "Brief explanation of why you are asking this question or choosing this verdict"
}}
"""


def build_freeform_step_prompt(
    claim: str,
    claim_date: str,
    qa_history: list[tuple[str, str]],
    turn: int,
    max_turns: int,
    force_verdict: bool = False,
) -> str:
    """Build the unconstrained free-form baseline prompt (no hypotheses, no A/B/C/D buckets)."""
    if force_verdict:
        instruction = (
            "You have reached the maximum number of search turns. You MUST set action to "
            "'verdict' and output your final verdict, confidence (0.0 to 1.0), and brief rationale "
            "grounded in the gathered evidence."
        )
    elif not qa_history:
        instruction = (
            "You have not retrieved any evidence yet. Set action to 'ask' and write whatever "
            "single natural-language search question you think is best to investigate this claim."
        )
    else:
        instruction = (
            "Decide whether you have sufficient evidence to render a final verdict (action='verdict' "
            "with calibrated confidence 0.0 to 1.0) OR need to ask one more standalone natural-language "
            "search question (action='ask') to investigate further."
        )
    return FREEFORM_STEP_TEMPLATE.format(
        claim=claim,
        claim_date=claim_date,
        turn=min(turn, max_turns),
        max_turns=max_turns,
        qa_history_block=format_qa_history(qa_history),
        instruction=instruction,
    )


FREEFORM_EXTRACT_SYSTEM_PROMPT = (
    "You extract a concise 1-2 sentence factual answer to a question strictly from a retrieved passage. "
    "Return strictly valid JSON."
)

FREEFORM_EXTRACT_TEMPLATE = """\
Question: {question}

Retrieved Passage:
{passage}

Return a JSON object:
{{
  "extracted_answer": "Concise 1-2 sentence factual summary grounded strictly in the passage."
}}
"""


def build_freeform_extract_prompt(question: str, passage: str) -> str:
    """Build the free-form answer extraction prompt."""
    return FREEFORM_EXTRACT_TEMPLATE.format(question=question, passage=passage)
