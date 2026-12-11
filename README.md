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

### Step B — Run evaluation (`bed_select` vs. `parallel_multi_query` vs. `free`)
Automatically checkpoints every claim to JSONL so interrupted runs resume cleanly. Supports three retriever backends:
- `--retriever bm25` — fast lexical baseline
- `--retriever hybrid --hybrid-pool 300` — BM25 top-300 pre-filter -> `mixedbread-ai/mxbai-embed-large-v1` dense reranking (~5s/claim on GPU)
- `--retriever faiss --embed-cache-dir cache/embeddings` — full dense index over all chunks with `.npy` disk caching

```bash
# Example: Hybrid dense retrieval on AVeriTeC train (streams per-claim stores on demand)
python fetch_averitec_dev.py --split train --per-class 25 --claims-only

python averitec_eval.py \
  --data-dir data/averitec_train \
  --claims-file train_stratified_100.json \
  --stream-hf-split train \
  --limit 20 \
  --retriever hybrid \
  --hybrid-pool 300 \
  --methods bed_select parallel_multi_query free \
  --proposer-temp 0.6 \
  --max-turns 2 \
  --top-k 3 \
  --claim-workers 2 \
  --model meta-llama/llama-3.1-8b-instruct \
  --output results/averitec_train20_dense_llama31_8b.jsonl
```

### Step C — Score with the official AVeriTeC Shared-Task Scorer
Uses the exact official Hungarian-METEOR `AVeriTeCEvaluator`:

```bash
# Score train split
python score_against_official.py \
  --eval-jsonl results/averitec_train20_dense_llama31_8b.jsonl \
  --dev-json data/averitec_train/train_stratified_100.json \
  --no-official-baseline

# Score dev split head-to-head against official AVeriTeC-BLOOM-7b baseline
python score_against_official.py \
  --eval-jsonl results/averitec_real_dev12_llama31_8b.jsonl \
  --include-full-500
```

---

## 4. Other Scripts

- **Post-cutoff strictly myopic 1-turn benchmark (4 unseen 2025–2026 claims):**
  ```bash
  python run_myopic_experiment.py --model meta-llama/llama-3.1-8b-instruct
  ```
- **Single-claim live BED loop (`class` vs. `hypothesis` vs. `baseline` vs. `free`):**
  ```bash
  python main.py --compare --model meta-llama/llama-3.1-8b-instruct --oracle-miss 0.10 --oracle-eps 0.04 --logprob-temp 1.0
  ```

---

## Results

### Paired BM25 vs. Hybrid Dense (`mxbai-embed-large-v1`) on AVeriTeC `train` (`N = 20` Stratified, `Llama-3.1-8B`, `max_turns=2`, `top_k=3`)

| Method | Retriever | Acc | Macro-F1 | Q-Only | Q+A | AV@0.20 | **AV@0.25*** | AV@0.30 | Avg Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bed_select` (`temp=1.1`) | BM25 | 30.0% | 0.251 | 0.362 | 0.221 | 0.200 | 0.050 | 0.000 | 95.0 |
| `bed_select` (`temp=1.1`) | Hybrid Dense | 30.0% | 0.229 | 0.353 | 0.241 | 0.100 | 0.100 | 0.100 | 95.0 |
| **`bed_select` (`temp=0.6`)** | **Hybrid Dense** | 35.0% | 0.293 | 0.378 | **0.257** | 0.250 | 0.150 | 0.100 | 95.0 |
| `free` | BM25 | 45.0% | 0.390 | 0.363 | 0.217 | 0.200 | 0.150 | 0.000 | 3.0 |
| `free` | Hybrid Dense | 35.0% | 0.343 | **0.395** | 0.241 | 0.200 | 0.150 | 0.100 | 3.0 |
| `parallel_multi_query` | BM25 | 45.0% | 0.365 | **0.395** | 0.241 | 0.300 | 0.200 | 0.000 | 2.0 |
| **`parallel_multi_query`** | **Hybrid Dense** | **50.0%** | **0.430** | 0.355 | 0.254 | **0.350** | **0.250** | **0.200** | **2.0** |

### Pilot Results on Official AVeriTeC `dev` (`N = 12` Stratified, `Llama-3.1-8B`, BM25 `top_k=3`, `max_turns=2`)

| System | Acc | Macro-F1 | Q-Only | Q+A | AV@0.20 | **AV@0.25*** | AV@0.30 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `AVeriTeC-BLOOM-7b` *(All 500 dev)* | 54.6% | 0.321 | 0.240 | 0.185 | 0.184 | **0.092** | 0.050 |
| Official `AVeriTeC-BLOOM-7b` *(Same 12)* | 16.7% | 0.091 | 0.224 | 0.196 | 0.083 | **0.083** | 0.000 |
| **`bed_select`** *(Class EIG)* | **50.0%** | **0.452** | 0.277 | 0.233 | **0.333** | **0.250** | 0.167 |
| **`free`** *(Unconstrained)* | 33.3% | 0.312 | 0.273 | **0.276** | 0.250 | **0.250** | **0.250** |
| **`class_aware_free`** *(4-class prompt)* | 25.0% | 0.229 | **0.307** | 0.250 | 0.167 | 0.167 | 0.083 |

*\* Official FEVER / AVeriTeC Shared-Task headline metric (veracity accuracy gated by Hungarian METEOR Q+A > 0.25).*
