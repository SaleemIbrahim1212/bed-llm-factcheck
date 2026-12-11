"""Dense FAISS retriever backed by `mixedbread-ai/mxbai-embed-large-v1`.

Implements `BaseRetriever` with:
  - Official mxbai-embed-large-v1 CLS pooling + L2 normalization + query instruction prefix.
  - Shared singleton model loader (loaded once on GPU in FP16 or CPU in FP32, thread-safe).
  - Exact inner-product search via `faiss.IndexFlatIP` (cosine similarity on unit vectors).
  - Optional on-disk embedding caching per claim for fast repeated experiments.
  - Optional `HybridFAISSRetriever` (fast BM25 pre-filter -> dense rerank) for CPU laptops.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

import numpy as np

from models import RetrievedPassage
from retriever import BaseRetriever, BM25ToyRetriever

DEFAULT_EMBED_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
MXBAI_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_FAISS_CHECKED = False
_FAISS_MODULE: Any | None = None
_FAISS_LOCK = threading.Lock()


def _get_faiss() -> Any | None:
    """Import `faiss` once; return None if unavailable or DLL init fails."""
    global _FAISS_CHECKED, _FAISS_MODULE
    with _FAISS_LOCK:
        if not _FAISS_CHECKED:
            _FAISS_CHECKED = True
            try:
                import faiss  # type: ignore

                _FAISS_MODULE = faiss
            except Exception:
                _FAISS_MODULE = None
        return _FAISS_MODULE


class _SharedDenseEncoder:
    """Thread-safe shared HuggingFace Transformers encoder (CLS pooling + L2 norm)."""

    _instances: dict[str, "_SharedDenseEncoder"] = {}
    _init_lock = threading.Lock()

    def __init__(self, model_name: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device == "cuda"
        self._lock = threading.Lock()

        dtype = torch.float16 if self.use_fp16 else torch.float32
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            try:
                self.model = AutoModel.from_pretrained(model_name, dtype=dtype, local_files_only=True)
            except TypeError:
                self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            try:
                self.model = AutoModel.from_pretrained(model_name, dtype=dtype)
            except TypeError:
                self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def get(cls, model_name: str = DEFAULT_EMBED_MODEL, device: str | None = None) -> "_SharedDenseEncoder":
        key = f"{model_name}::{device or 'auto'}"
        with cls._init_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(model_name=model_name, device=device)
            return cls._instances[key]

    def encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
        max_length: int = 384,
        is_query: bool = False,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape `(len(texts), dim)`.

        Uses length-sorted batching to avoid padding short passages up to `max_length`,
        giving a 2-4x speedup on GPU with exact order preservation.
        """
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        if is_query and "mxbai-embed" in self.model_name.lower():
            prepared = [f"{MXBAI_QUERY_PREFIX}{t}" for t in texts]
        else:
            prepared = texts

        bs = batch_size or (128 if self.device == "cuda" else 16)

        # Sort by character length so each batch pads only to its local max length
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
        sorted_texts = [prepared[i] for i in order]
        chunks: list[np.ndarray] = []

        with self._lock, torch.inference_mode():
            for start in range(0, len(sorted_texts), bs):
                batch = sorted_texts[start : start + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self.model(**enc)
                # Official mxbai-embed-large-v1 pooling: CLS token (index 0)
                emb = outputs.last_hidden_state[:, 0]
                emb = F.normalize(emb.float(), p=2, dim=-1)
                chunks.append(emb.cpu().numpy().astype(np.float32))

        sorted_mat = np.vstack(chunks)
        out = np.empty_like(sorted_mat)
        for sorted_pos, orig_idx in enumerate(order):
            out[orig_idx] = sorted_mat[sorted_pos]
        return out


def _cache_key(model_name: str, passages: list[RetrievedPassage]) -> str:
    h = hashlib.sha1()
    h.update(model_name.encode("utf-8"))
    h.update(str(len(passages)).encode("utf-8"))
    if passages:
        h.update(passages[0].doc_id.encode("utf-8"))
        h.update(passages[0].text[:120].encode("utf-8"))
        h.update(passages[-1].doc_id.encode("utf-8"))
        h.update(passages[-1].text[:120].encode("utf-8"))
    return h.hexdigest()[:16]


class FAISSRetriever(BaseRetriever):
    """Full dense retriever backed by `mixedbread-ai/mxbai-embed-large-v1`.

    Uses `faiss.IndexFlatIP` when `faiss` is loadable, and falls back seamlessly to
    exact NumPy BLAS inner-product search (mathematically identical to `IndexFlatIP`)
    if `faiss` is unavailable or fails DLL initialization on Windows.
    """

    def __init__(
        self,
        corpus: list[RetrievedPassage],
        model_name: str = DEFAULT_EMBED_MODEL,
        device: str | None = None,
        batch_size: int | None = None,
        cache_dir: str | Path | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.corpus = list(corpus)
        self.model_name = model_name
        self.encoder = encoder or _SharedDenseEncoder.get(model_name=model_name, device=device)
        self._index: Any | None = None
        self._embeddings: np.ndarray | None = None

        if not self.corpus:
            return

        embeddings: np.ndarray | None = None
        cache_file: Path | None = None
        if cache_dir is not None:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cache_file = cdir / f"emb_{_cache_key(model_name, self.corpus)}.npy"
            if cache_file.exists():
                loaded = np.load(cache_file)
                if loaded.shape[0] == len(self.corpus):
                    embeddings = loaded.astype(np.float32, copy=False)

        if embeddings is None:
            texts = [p.text for p in self.corpus]
            embeddings = self.encoder.encode(texts, batch_size=batch_size, is_query=False)
            if cache_file is not None:
                np.save(cache_file, embeddings)

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._embeddings = embeddings

        faiss_mod = _get_faiss()
        if faiss_mod is not None:
            try:
                dim = int(embeddings.shape[1])
                index = faiss_mod.IndexFlatIP(dim)
                index.add(embeddings)
                self._index = index
            except Exception:
                self._index = None

    def retrieve(self, query: str, top_k: int = 1) -> list[RetrievedPassage]:
        if not self.corpus or self._embeddings is None:
            return []
        q_emb = np.ascontiguousarray(self.encoder.encode([query], is_query=True), dtype=np.float32)
        k = min(max(1, top_k), len(self.corpus))

        if self._index is not None:
            scores_arr, indices_arr = self._index.search(q_emb, k)
            top_scores = scores_arr[0].tolist()
            top_indices = indices_arr[0].tolist()
        else:
            sims = self._embeddings @ q_emb[0]
            top_idx = np.argsort(-sims, kind="stable")[:k]
            top_indices = [int(i) for i in top_idx]
            top_scores = [float(sims[i]) for i in top_indices]

        results: list[RetrievedPassage] = []
        for score, idx in zip(top_scores, top_indices):
            if idx < 0 or idx >= len(self.corpus):
                continue
            doc = self.corpus[idx]
            results.append(doc.model_copy(update={"score": round(float(score), 4)}))
        return results


class HybridFAISSRetriever(BaseRetriever):
    """Two-stage retriever: fast BM25 pre-filter -> dense FAISS (`mxbai-embed-large-v1`) rerank.

    Useful on CPU-only machines or very large (>20k chunks) knowledge stores.
    """

    def __init__(
        self,
        corpus: list[RetrievedPassage],
        model_name: str = DEFAULT_EMBED_MODEL,
        candidate_pool: int = 300,
        device: str | None = None,
        batch_size: int | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.corpus = list(corpus)
        self.candidate_pool = candidate_pool
        self.batch_size = batch_size
        self.bm25 = BM25ToyRetriever(corpus=self.corpus)
        self.encoder = encoder or _SharedDenseEncoder.get(model_name=model_name, device=device)
        self._emb_cache: dict[str, np.ndarray] = {}

    def retrieve(self, query: str, top_k: int = 1) -> list[RetrievedPassage]:
        if not self.corpus:
            return []
        pool_k = min(max(top_k, self.candidate_pool), len(self.corpus))
        candidates = self.bm25.retrieve(query, top_k=pool_k)

        missing = [p for p in candidates if p.doc_id not in self._emb_cache]
        if missing:
            vecs = self.encoder.encode(
                [p.text for p in missing],
                batch_size=self.batch_size,
                is_query=False,
            )
            for p, v in zip(missing, vecs):
                self._emb_cache[p.doc_id] = v

        mat = np.vstack([self._emb_cache[p.doc_id] for p in candidates]).astype(np.float32)
        q_vec = self.encoder.encode([query], is_query=True)[0]
        sims = mat @ q_vec
        order = np.argsort(-sims)[: max(1, top_k)]

        return [
            candidates[int(i)].model_copy(update={"score": round(float(sims[int(i)]), 4)})
            for i in order
        ]
