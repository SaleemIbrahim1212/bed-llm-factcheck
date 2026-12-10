# bed-llm-factcheck

Class-Stratified Bayesian Experimental Design (`BED-LLM`) for AVeriTeC fact-checking.

Uses explicit single-token `top_logprobs` over discrete answer buckets (`A/B/C/D`) to compute **Class-Marginalized Expected Information Gain** $I(C; Y \mid x)$ for question selection, sends **only** the winning natural-language question to a retriever, and passes the **full retrieved passages** to a shared LLM judge.

---

## 1. Setup

```bash
git clone https://github.com/SaleemIbrahim1212/bed-llm-factcheck.git
cd bed-llm-factcheck
pip install -r requirements.txt
```

Configure an OpenAI-compatible endpoint (OpenRouter, OpenAI, vLLM, or Ollama) for live runs:

```bash
cp .env.example .env
```

Edit `.env` with your credentials (example for OpenRouter):

```env
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=meta-llama/llama-3.1-8b-instruct
```

*(Any model/endpoint that supports `logprobs=True` and `top_logprobs` works.)*

---

## 2. Verify Offline (No API Key Needed)

Run the unit tests (BED math + AVeriTeC loader/metrics):

```bash
python -m pytest -v
```

Run the mock AVeriTeC evaluation harness (`data/mock_averitec/`):

```bash
python averitec_eval.py --mock --overwrite
```

Run the single-claim interactive CLI viewer:

```bash
python main.py --mock --objective class
python main.py --mock --compare
```

---

## 3. Run on Real AVeriTeC `dev`

### Step A — Fetch official `dev.json` + stratified knowledge stores
Selectively extracts only the needed per-claim `<claim_id>.json` files from the 11.5 GB HuggingFace archive via HTTP Range requests (takes ~1 minute for 12 claims):

```bash
# 3 claims per AVeriTeC class = 12 claims total (use --per-class 10 for 40 claims)
python fetch_averitec_dev.py --per-class 3
```

### Step B — Run evaluation (`bed_select` vs. `class_aware_free` vs. `free`)
Automatically checkpoints every claim to JSONL so interrupted runs resume cleanly:

```bash
python averitec_eval.py \
  --data-dir data/averitec_dev \
  --claims-file dev_stratified_12.json \
  --methods bed_select class_aware_free free \
  --max-turns 2 \
  --top-k 3 \
  --model meta-llama/llama-3.1-8b-instruct \
  --output results/averitec_real_dev12_llama31_8b.jsonl
```

### Step C — Score against the official AVeriTeC Shared-Task baseline
Scores your JSONL output head-to-head against the official `AVeriTeC-BLOOM-7b` baseline using the exact official Hungarian-METEOR `AVeriTeCEvaluator` (auto-downloads `dev.json`, official baseline predictions, and NLTK `punkt_tab`/`wordnet` if missing):

```bash
python score_against_official.py \
  --eval-jsonl results/averitec_real_dev12_llama31_8b.jsonl \
  --include-full-500
```

---

## 4. Other Scripts & Custom Retrievers

- **Post-cutoff strictly myopic 1-turn benchmark (4 unseen 2025–2026 claims):**
  ```bash
  python run_myopic_experiment.py --model meta-llama/llama-3.1-8b-instruct
  ```
- **Single-claim live BED loop (`class` vs. `hypothesis` vs. `baseline` vs. `free`):**
  ```bash
  python main.py --compare --model meta-llama/llama-3.1-8b-instruct --oracle-miss 0.10 --oracle-eps 0.04 --logprob-temp 1.0
  ```
- **Swap BM25 for FAISS + `mxbai-embed-large-v1`:**
  Implement `BaseRetriever` (from `retriever.py`) and register it inside `build_retriever()` in `averitec_data.py`, then pass `--retriever faiss` to `averitec_eval.py`.

---

## Pilot Results (Official AVeriTeC `dev`, `N = 12` Stratified, `meta-llama/llama-3.1-8b-instruct`, BM25 `top_k=3`, `max_turns=2`)

| System | Acc | Macro-F1 | Q-Only | Q+A | AV@0.20 | **AV@0.25*** | AV@0.30 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `AVeriTeC-BLOOM-7b` *(All 500 dev)* | 54.6% | 0.321 | 0.240 | 0.185 | 0.184 | **0.092** | 0.050 |
| Official `AVeriTeC-BLOOM-7b` *(Same 12)* | 16.7% | 0.091 | 0.224 | 0.196 | 0.083 | **0.083** | 0.000 |
| **`bed_select`** *(Class EIG)* | **50.0%** | **0.452** | 0.277 | 0.233 | **0.333** | **0.250** | 0.167 |
| **`free`** *(Unconstrained)* | 33.3% | 0.312 | 0.273 | **0.276** | 0.250 | **0.250** | **0.250** |
| **`class_aware_free`** *(4-class prompt)* | 25.0% | 0.229 | **0.307** | 0.250 | 0.167 | 0.167 | 0.083 |

*\* Official FEVER / AVeriTeC Shared-Task headline metric (veracity accuracy gated by Hungarian METEOR Q+A > 0.25).*
