"""Retriever interface and local BM25 toy retriever for the fact-checking demo."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter

from models import RetrievedPassage

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "where",
        "which",
        "with",
    }
)


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


class BaseRetriever(ABC):
    """Abstract retriever interface.

    Designed so dense retrievers (e.g., FAISS + `mixedbread-ai/mxbai-embed-large-v1`)
    can be dropped in without changing the BED loop:

        class FAISSRetriever(BaseRetriever):
            def __init__(self, index_path: str, model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
                ...
            def retrieve(self, query: str, top_k: int = 1) -> list[RetrievedPassage]:
                ...
    """

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 1) -> list[RetrievedPassage]:
        """Retrieve the top-k passages for a standalone natural-language query."""


DEMO_CORPUS: list[RetrievedPassage] = [
    RetrievedPassage(
        doc_id="doc-01",
        title="UN Comtrade & WTO Global Merchandise Trade Commodity Rankings",
        source="UN Comtrade / World Trade Organization Trade Statistics",
        text=(
            "According to UN Comtrade and WTO global merchandise trade rankings by annual export "
            "value, crude petroleum oil is the single most traded physical commodity worldwide, "
            "followed far ahead of coffee by refined petroleum products, natural gas, gold, iron ore, "
            "copper ore and refined copper, coal, and aluminum. Coffee does not rank second globally; "
            "it sits well outside the top 50 internationally traded commodities by dollar export value."
        ),
    ),
    RetrievedPassage(
        doc_id="doc-02",
        title="Origin of the 'Coffee Is Second After Oil' Trade Myth",
        source="Trade Fact-Check Archive / UNCTAD Historical Commodity Review",
        text=(
            "Fact-checkers and trade economists trace the widespread claim that coffee is the second "
            "most traded commodity after oil to a misquoted and outdated statistic from the 1970s to "
            "1990s. Older UNCTAD commodity summaries noted that coffee was briefly the second largest "
            "legal commodity exported specifically by developing countries—not the second most traded "
            "commodity in the entire world. Repeating the line as a current global ranking is a "
            "documented myth."
        ),
    ),
    RetrievedPassage(
        doc_id="doc-03",
        title="Global Coffee Export Value Compared to Crude Oil and Natural Gas",
        source="International Coffee Organization (ICO) & UN Comtrade Value Report",
        text=(
            "Annual global exports of green and roasted coffee total roughly $40 billion to $50 "
            "billion in recent years. By comparison, global international trade in crude oil exceeds "
            "$1.3 trillion per year, refined petroleum oils approach $950 billion, and natural gas "
            "exceeds $400 billion annually—meaning major energy commodities trade at ten to thirty "
            "times the annual dollar value of coffee."
        ),
    ),
    RetrievedPassage(
        doc_id="doc-04",
        title="Per-Capita Coffee Consumption Leaders: Finland and the Nordic Region",
        source="Global Beverage Culture Almanac",
        text=(
            "Finland consistently leads the world in coffee consumption per capita, averaging "
            "roughly 12 kilograms of roasted coffee per person each year, followed by Norway at "
            "nearly 10 kilograms and Iceland at around 9 kilograms. Light-roast filter coffee breaks "
            "('kahvitauko') are an entrenched workplace tradition across Finnish society."
        ),
    ),
    RetrievedPassage(
        doc_id="doc-05",
        title="Agricultural Commodity Export Value Comparison: Soybeans, Grains, and Coffee",
        source="FAO & WTO Agricultural Trade Yearbook",
        text=(
            "Even when restricting the benchmark to agricultural and food commodities and excluding "
            "energy and metals, coffee is not the top non-oil traded commodity. Global annual export "
            "values for soybeans (around $95 billion), wheat (over $60 billion), corn/maize (over "
            "$55 billion), palm oil (around $50 billion), and beef and dairy products consistently "
            "exceed or rival coffee's ~$45 billion global export value."
        ),
    ),
    RetrievedPassage(
        doc_id="doc-06",
        title="Standardization and Availability of Global HS-Code Trade Data",
        source="UN Statistics Division — Harmonized System (HS) Methodology Guide",
        text=(
            "UN Comtrade compiles standardized, publicly accessible merchandise trade statistics "
            "reported by over 190 countries under the World Customs Organization Harmonized System "
            "(HS). Coffee (HS 0901), crude petroleum (HS 2709), refined petroleum (HS 2710), natural "
            "gas (HS 2711), and major metals and grains are tracked annually in comparable U.S. "
            "dollar export values, providing authoritative data for cross-commodity rankings."
        ),
    ),
]


class BM25ToyRetriever(BaseRetriever):
    """Lightweight Okapi BM25 retriever with an inverted index (scales cleanly to 10k+ passages)."""

    def __init__(
        self,
        corpus: list[RetrievedPassage] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus: list[RetrievedPassage] = list(corpus) if corpus is not None else list(DEMO_CORPUS)
        self.k1 = k1
        self.b = b

        self._doc_lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}

        for idx, doc in enumerate(self.corpus):
            toks = _tokenize(f"{doc.title} {doc.text}")
            self._doc_lengths.append(len(toks))
            freqs = Counter(toks)
            for term, tf in freqs.items():
                self._postings.setdefault(term, []).append((idx, tf))

        num_docs = len(self.corpus)
        self._avgdl: float = (
            sum(self._doc_lengths) / num_docs if num_docs else 1.0
        )
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (num_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    def retrieve(self, query: str, top_k: int = 1) -> list[RetrievedPassage]:
        if not self.corpus:
            return []
        query_tokens = _tokenize(query)
        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl

        for term in query_tokens:
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term]
            for doc_idx, tf in plist:
                doc_len = self._doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0)) / denom

        # Sort hits descending by score; pad with earliest docs if fewer than top_k hits.
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top_n = max(1, top_k)
        results: list[RetrievedPassage] = []
        seen: set[int] = set()
        for doc_idx, score in ranked[:top_n]:
            seen.add(doc_idx)
            doc = self.corpus[doc_idx]
            results.append(doc.model_copy(update={"score": round(float(score), 4)}))

        if len(results) < top_n:
            for idx, doc in enumerate(self.corpus):
                if idx in seen:
                    continue
                results.append(doc.model_copy(update={"score": 0.0}))
                if len(results) >= top_n:
                    break
        return results
