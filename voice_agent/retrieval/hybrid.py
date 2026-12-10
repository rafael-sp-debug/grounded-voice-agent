"""Hybrid retrieval over a folder of Markdown documents.

Lexical TF-IDF and dense sentence embeddings are scored independently against every
chunk, fused with Reciprocal Rank Fusion (RRF), and finally re-ordered with an
exact-title boost. If the embedding model is unavailable the search degrades to
TF-IDF only, so the voice agent never loses its knowledge tool.

Design notes
------------
* Chunking follows the document structure: one chunk per ``## heading`` section,
  with long sections split by size and the heading repeated on every sub-chunk so
  no fragment loses track of what it describes.
* Tiny fragments are merged into a neighbour: a 5-word chunk wins on TF-IDF against
  the long chunk that actually holds the answer (fewer words, higher term frequency).
* Accents are stripped before tokenising so "categoría" and "categoria" match.
* Corpus embeddings are computed once and cached on disk, keyed by a hash of the
  chunk contents, so a live conversation never waits for re-indexing.
* RRF fuses *ranks*, not raw scores: TF-IDF cosine and embedding cosine live on
  different scales, so summing them would favour whichever has larger numbers.
"""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Lower than the textbook k=60 (Cormack et al., 2009): with k=60 a family of many
# near-identical chunks (e.g. dozens of spare parts of one product) can outrank the
# single chunk that is #1 in one of the two rankings. A smaller k gives the head of
# each ranking more weight relative to a long mediocre tail.
RRF_K = 10

MAX_CHUNK_WORDS = 220
SPLIT_WORDS = 180
MIN_CHUNK_WORDS = 20


@dataclass
class Chunk:
    id: str
    text: str
    source: str

    @property
    def title(self) -> str:
        first = self.text.split("\n", 1)[0]
        return first[2:].strip() if first.startswith("##") else ""


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    method: str


# --------------------------------------------------------------------------- text

def strip_accents(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def tokenize(text: str) -> list[str]:
    # Words of 2+ characters, plus single digits ("Voyager 1" vs "Voyager 2").
    return re.findall(r"\b\w{2,}\b|\b\d\b", strip_accents(text.lower()))


def split_sections(text: str, pattern: str = r"^##\s+.*$") -> list[str]:
    """One chunk per ``##`` section; text before the first heading is its own chunk."""
    bodies = re.split(pattern, text, flags=re.MULTILINE)
    headers = re.findall(pattern, text, flags=re.MULTILINE)
    chunks = [bodies[0].strip()] if bodies[0].strip() else []
    for header, body in zip(headers, bodies[1:]):
        if body.strip():
            chunks.append(f"{header}\n{body.strip()}")
    return chunks


def split_by_size(text: str, max_words: int = SPLIT_WORDS, min_words: int = MIN_CHUNK_WORDS) -> list[str]:
    """Group paragraphs into ~max_words chunks; never leave a fragment under min_words alone.

    Tolerates text extracted from Word/PDF that only has single line breaks.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()] or ([text.strip()] if text.strip() else [])

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for p in paragraphs:
        words = p.split()
        if len(words) > max_words:
            prefix = ""
            if current:
                if current_words < min_words:
                    prefix = "\n\n".join(current) + "\n\n"
                else:
                    chunks.append("\n\n".join(current))
                current, current_words = [], 0
            slices = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
            slices[0] = prefix + slices[0]
            chunks.extend(slices)
            continue
        if current and current_words + len(words) > max_words:
            chunks.append("\n\n".join(current))
            current, current_words = [], 0
        current.append(p)
        current_words += len(words)
    if current:
        tail = "\n\n".join(current)
        if current_words < min_words and chunks:
            chunks[-1] += "\n\n" + tail
        else:
            chunks.append(tail)
    return chunks


def chunk_document(name: str, content: str, redact: Optional[Callable[[str], str]] = None) -> list[Chunk]:
    pieces = split_sections(content) or [content]
    # A preamble that is only the document's "# Title" carries no facts: drop it.
    if len(pieces) > 1 and pieces[0].startswith("# ") and "\n" not in pieces[0].strip():
        pieces = pieces[1:]
    final: list[str] = []
    for piece in pieces:
        if len(piece.split()) <= MAX_CHUNK_WORDS:
            final.append(piece)
            continue
        head, _, rest = piece.partition("\n")
        header = head if head.startswith("##") else None
        body = rest if header else piece
        final.extend(f"{header}\n{sub}" if header else sub for sub in split_by_size(body))
    if redact:
        final = [redact(t) for t in final]
    return [Chunk(id=f"{name}_{i}", text=t, source=name) for i, t in enumerate(final)]


# ------------------------------------------------------------------------ scoring

def tfidf_scores(query: str, chunks: list[Chunk]) -> list[float]:
    """Cosine similarity between TF-IDF vectors of the query and of every chunk."""
    q_tokens = tokenize(query)
    if not q_tokens:
        return [0.0] * len(chunks)
    docs = [tokenize(c.text) for c in chunks]
    n = len(chunks)
    vocab = set(q_tokens)
    df = {t: sum(1 for d in docs if t in d) for t in vocab}

    def idf(token: str) -> float:
        return math.log((1 + n) / (1 + df.get(token, 0))) + 1

    q_vec = {t: (q_tokens.count(t) / len(q_tokens)) * idf(t) for t in vocab}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))

    out = []
    for tokens in docs:
        if not tokens:
            out.append(0.0)
            continue
        dot = norm_sq = 0.0
        for t in set(tokens):
            tf = tokens.count(t) / len(tokens)
            w = tf * (idf(t) if t in vocab else math.log(1 + n) + 1)
            norm_sq += w * w
            if t in vocab:
                dot += w * q_vec[t]
        d_norm = math.sqrt(norm_sq)
        out.append(dot / (q_norm * d_norm) if q_norm and d_norm else 0.0)
    return out


def rrf_fuse(rankings: Iterable[list[float]], k: int = RRF_K) -> list[float]:
    """Reciprocal Rank Fusion: sum of 1/(k + rank) over each ranking."""
    fused: Optional[list[float]] = None
    for scores in rankings:
        if fused is None:
            fused = [0.0] * len(scores)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for rank, idx in enumerate(order):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused or []


def exact_title_hits(query: str, chunks: list[Chunk]) -> set[int]:
    """Chunks whose whole ``##`` title is contained in the query.

    Neither TF-IDF nor embeddings can tell "the product" from "a part of the
    product" when both share the same vocabulary; a title fully named in the
    question is a strong, model-independent signal.
    """
    q = set(tokenize(query))
    hits = set()
    for i, c in enumerate(chunks):
        title_tokens = set(tokenize(c.title))
        if q and title_tokens and title_tokens.issubset(q):
            hits.add(i)
    return hits


# ---------------------------------------------------------------------- retriever

@dataclass
class HybridRetriever:
    docs_dir: Path
    cache_path: Optional[Path] = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    redact: Optional[Callable[[str], str]] = None
    use_embeddings: bool = True
    _model: object = field(default=None, init=False, repr=False)  # None: not tried; False: unavailable

    def load_chunks(self) -> list[Chunk]:
        """Re-read on every query: documents published from an admin UI are live immediately."""
        chunks: list[Chunk] = []
        if not self.docs_dir.is_dir():
            return chunks
        for path in sorted(self.docs_dir.glob("*.md")):
            chunks.extend(chunk_document(path.name, path.read_text(encoding="utf-8"), self.redact))
        return chunks

    # -- embeddings
    def _encoder(self):
        if not self.use_embeddings:
            return None
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.embedding_model)
            except Exception as exc:  # missing package, no weights, no GPU...
                print(f"[retrieval] embeddings unavailable, TF-IDF only: {exc}")
                self._model = False
        return self._model or None

    def _corpus_embeddings(self, model, chunks: list[Chunk]):
        key = hashlib.sha256()
        for c in chunks:
            key.update(c.id.encode() + b"\0" + c.text.encode() + b"\1")
        digest = key.hexdigest()
        if self.cache_path and self.cache_path.exists():
            try:
                cached = pickle.loads(self.cache_path.read_bytes())
                if cached.get("key") == digest:
                    return cached["embeddings"]
            except Exception as exc:
                print(f"[retrieval] corrupt embedding cache, rebuilding: {exc}")
        emb = model.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_bytes(pickle.dumps({"key": digest, "embeddings": emb}))
            except OSError as exc:
                print(f"[retrieval] could not write embedding cache: {exc}")
        return emb

    def _embedding_scores(self, model, query: str, chunks: list[Chunk]) -> list[float]:
        import numpy as np
        corpus = np.asarray(self._corpus_embeddings(model, chunks))
        q = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return [float(s) for s in corpus @ q]  # normalised vectors: dot product == cosine

    # -- search
    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        chunks = self.load_chunks()
        if not chunks:
            return []
        lexical = tfidf_scores(query, chunks)
        model = self._encoder()
        method = "tfidf"
        scores = lexical
        if model is not None:
            try:
                scores = rrf_fuse([lexical, self._embedding_scores(model, query, chunks)])
                method = "hybrid-rrf"
            except Exception as exc:
                print(f"[retrieval] hybrid search failed, TF-IDF only: {exc}")
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        boosted = exact_title_hits(query, chunks)
        order = [i for i in order if i in boosted] + [i for i in order if i not in boosted]
        results = [SearchResult(chunks[i], scores[i], method) for i in order[:k]]
        if method == "tfidf":
            results = [r for r in results if r.score > 0.001] or results[:1]
        return results

    def search_text(self, query: str, k: int = 8, max_chars: int = 6000) -> str:
        """What the LLM receives as the tool result: plain text, bounded in size."""
        results = self.search(query, k)
        if not results:
            return "No relevant information was found in the knowledge base."
        return "\n\n".join(r.chunk.text for r in results)[:max_chars]


def from_env() -> HybridRetriever:
    docs = Path(os.environ.get("VOICE_AGENT_DOCS", "knowledge"))
    return HybridRetriever(
        docs_dir=docs,
        cache_path=Path(os.environ.get("VOICE_AGENT_CACHE", ".cache/embeddings.pkl")),
        use_embeddings=os.environ.get("VOICE_AGENT_EMBEDDINGS", "1") != "0",
    )
