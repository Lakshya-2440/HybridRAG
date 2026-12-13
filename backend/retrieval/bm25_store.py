import json
import re
from rank_bm25 import BM25Okapi

try:
    from config import settings
except ImportError:  # pragma: no cover
    from ..config import settings

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
SUBTOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []
    for tok in TOKEN_PATTERN.findall(lowered):
        tokens.append(tok)
        parts = SUBTOKEN_PATTERN.findall(tok)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25Store:
    def __init__(self):
        self.corpus: list[dict] = []
        self.index: BM25Okapi | None = None
        self._load_from_disk()

    def _load_from_disk(self):
        try:
            with open(settings.bm25_corpus_path) as f:
                self.corpus = json.load(f)
            self._build_index()
        except FileNotFoundError:
            pass

    def _build_index(self):
        if self.corpus:
            tokenized = [_tokenize(doc["text"]) for doc in self.corpus]
            self.index = BM25Okapi(tokenized)
        else:
            self.index = None

    def rebuild_from_vector_store(self, chunks: list[dict]):
        self.corpus = chunks
        self._build_index()
        with open(settings.bm25_corpus_path, "w") as f:
            json.dump(self.corpus, f)

    def query(self, query_text: str, top_k: int) -> list[dict]:
        if not self.index or not self.corpus or top_k <= 0:
            return []
        tokens = _tokenize(query_text)
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        query_set = set(tokens)
        scored: list[tuple[float, dict]] = []
        for i, doc in enumerate(self.corpus):
            score = float(scores[i])
            if score <= 0:
                # BM25Okapi IDF is 0 when df == N/2 (common in 2-chunk corpora); fall back to term overlap
                doc_tokens = set(_tokenize(doc["text"]))
                overlap = len(query_set & doc_tokens)
                if overlap > 0:
                    score = float(overlap) * 0.1
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{**doc, "bm25_score": score} for score, doc in scored[:top_k]]


bm25_store = BM25Store()
