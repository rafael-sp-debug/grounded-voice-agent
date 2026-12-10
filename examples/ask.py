"""Query the knowledge base offline, exactly as the search_knowledge tool would.

    python examples/ask.py "how long is a day on Venus?"
    python examples/ask.py "planet with the most moons" --k 3 --tfidf-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.retrieval import HybridRetriever  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("query")
p.add_argument("--docs", type=Path, default=Path("knowledge"))
p.add_argument("--k", type=int, default=3)
p.add_argument("--tfidf-only", action="store_true")
a = p.parse_args()

retriever = HybridRetriever(a.docs, cache_path=Path(".cache/embeddings.pkl"), use_embeddings=not a.tfidf_only)
for rank, r in enumerate(retriever.search(a.query, a.k), 1):
    print(f"[{rank}] {r.method} score={r.score:.4f}  {r.chunk.source} :: {r.chunk.title or r.chunk.text[:60]}")
