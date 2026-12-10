# Class-Stratified BED-LLM Fact-Checking & AVeriTeC Evaluation Harness

A clean, modular Python prototype comparing **Class-Stratified Bayesian Experimental Design (`bed_select`)** against low-cost baselines (**`class_aware_free`** and **`free`**) on AVeriTeC-formatted fact-checking tasks.

Every method uses the **exact same retriever** and **exact same full-text LLM verdict judge**, so accuracy and URL-recall gains come purely from **question selection**.

---

## Quickstart (30 seconds)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests (BED math + AVeriTeC data/eval pipeline)
python -m pytest -v

# 3. Run the offline mock AVeriTeC task (no API key needed)
python averitec_eval.py --mock --overwrite

# 4. Run live against OpenAI / OpenRouter / vLLM / Ollama
cp .env.example .env   # then set OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
python averitec_eval.py --data-dir data/mock_averitec --model meta-llama/llama-3.1-8b-instruct --overwrite
```

---

## Project Layout (Modular Architecture)

```text
.
├── models.py                    # Pydantic schemas (Hypothesis, CandidateQuestion, RetrievedPassage, etc.)
├── prompts.py                   # Class-specific hypothesis prompts, proposer, likelihood, and free-form prompts
├── bed_math.py                  # Class priors, I(Theta; Y|x), I(C; Y|x), Bayes update, noisy-oracle channel
├── llm_client.py                # OpenAI-compatible client (OpenAI / OpenRouter / vLLM / Ollama) + MockLLMClient
├── retriever.py                 # BaseRetriever interface + built-in Okapi BM25 retriever
├── averitec_data.py             # Loads AVeriTeC dev.json + JSONL/JSON per-claim knowledge_store/<id>.json
├── averitec_eval.py             # Main evaluation harness (bed_select vs class_aware_free vs free, checkpointing, Macro-F1)
├── fetch_averitec_dev.py        # Selectively extracts official AVeriTeC dev knowledge stores via HTTP Range
├── run_myopic_experiment.py     # Controlled 1-turn post-cutoff myopic experiment script
├── main.py                      # Single-claim interactive BED-LLM CLI viewer (--mock / --compare)
├── data/mock_averitec/          # Realistic mock AVeriTeC task matching the exact official AVeriTeC schema
│   ├── dev.json                 # 4 post-cutoff claims (1 per AVeriTeC class) with metadata & gold Q+A URLs
│   └── knowledge_store/         # Per-claim JSONL files (0.json..3.json) with {"url", "query", "url2text"}
├── results/                     # Saved pilot JSON/JSONL traces (Llama-3.1-8B mock & real AVeriTeC dev-12)
└── tests/
    ├── test_bed_math.py         # Unit tests for EIG, class priors, Bayes update, and oracle noise channel
    └── test_averitec_pipeline.py # End-to-end tests for AVeriTeC loader, chunker, metrics, and mock eval
```

---

## Running on Real AVeriTeC Data

You can selectively fetch official AVeriTeC `dev.json` + stratified per-claim knowledge stores **without** downloading the full 11.5 GB archive using HTTP Range extraction:

```bash
# Fetch official dev.json + 12 stratified per-claim knowledge stores (3 per class)
python fetch_averitec_dev.py --per-class 3

# Evaluate (automatically checkpoints & resumes)
python averitec_eval.py \
  --data-dir data/averitec_dev \
  --claims-file dev_stratified_12.json \
  --max-turns 2 \
  --top-k 3 \
  --model meta-llama/llama-3.1-8b-instruct \
  --output results/averitec_real_dev12.jsonl
```

Or point `--data-dir` directly at an existing local AVeriTeC folder (`averitec_data.py` auto-detects `knowledge_store/<id>.json`, `output_dev/<id>.json`, and `data_store/dev/<id>.json`).

### Pilot Result (Official AVeriTeC `dev`, `N = 12` stratified, `meta-llama/llama-3.1-8b-instruct`, BM25 `top_k=3`, `max_turns=2`)

| Method | Accuracy | Macro-F1 | Supported F1 | Refuted F1 | Conflicting F1 | NEI F1 | Avg Calls / Claim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bed_select`** *(Class EIG)* | **50.0%** | **0.452** | **0.857** | **0.667** | **0.286** | 0.000 | 95.0 |
| **`free`** *(Unconstrained)* | 33.3% | 0.312 | 0.333 | 0.667 | 0.250 | 0.000 | 3.0 |
| **`class_aware_free`** *(4-class prompt)* | 25.0% | 0.229 | 0.333 | 0.333 | 0.250 | 0.000 | 3.0 |

---

## Swapping BM25 for FAISS + `mxbai-embed-large-v1`

Only **one** function needs a 10-line addition — `build_retriever()` in `averitec_data.py`:

```python
# In retriever.py (or a new faiss_retriever.py):
class FAISSRetriever(BaseRetriever):
    def __init__(self, passages: list[RetrievedPassage], model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
        ...
    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedPassage]:
        ...

# In averitec_data.py -> build_retriever():
if backend == "faiss":
    return FAISSRetriever(passages)
```

Then run with `--retriever faiss` — zero changes needed in `averitec_eval.py`, `bed_math.py`, or `llm_client.py`.

---

## Evaluation Methods Explained

| Flag (`--methods`) | How It Picks Questions | Verdict Judge | Approx. Calls / Turn |
| :--- | :--- | :--- | :---: |
| `bed_select` | Generates 8 class-stratified hypotheses, proposes `M=5` candidates, picks $\arg\max_x I(C; Y \mid x)$ via `top_logprobs` | Shared Full-Text LLM Judge | ~45 (+1 judge) |
| `class_aware_free` | Single LLM call explicitly reminded of all 4 AVeriTeC classes (no EIG / no logprobs) | Shared Full-Text LLM Judge | 1 (+1 judge) |
| `free` | Unconstrained free-form LLM questioner (no 4-class framing, no EIG) | Shared Full-Text LLM Judge | 1 (+1 judge) |

Metrics printed per method: **4-Class Accuracy**, **Macro-F1**, **Gold-URL Retrieval Recall**, and **Avg LLM Calls / Claim**.
