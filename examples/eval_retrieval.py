"""Compare lexical, dense and hybrid retrieval on a small labelled query set.

    python examples/eval_retrieval.py

Each query is labelled with the ``##`` section that answers it. Queries are mixed on
purpose: exact names and codes (lexical wins), paraphrases with no shared words
(dense wins), and near-duplicate titles (title boost wins).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.retrieval import HybridRetriever  # noqa: E402
from voice_agent.retrieval.hybrid import exact_title_hits, rrf_fuse, tfidf_scores  # noqa: E402

QUERIES = [
    ("Which planet has the most moons?", "Saturn"),
    ("Where is it hot enough to melt lead?", "Venus"),
    ("the world that spins lying down", "Uranus"),
    ("biggest volcano we know of", "Mars"),
    ("fastest thing people ever built", "Parker Solar Probe"),
    ("telescope with golden mirror segments", "James Webb Space Telescope"),
    ("Voyager 1", "Voyager 1"),
    ("Voyager 2", "Voyager 2"),
    ("JWST", "James Webb Space Telescope"),
    ("Tombaugh Regio", "Pluto"),
    ("Occator Crater", "Ceres"),
    ("Is there a discount for small kids?", "Tickets"),
    ("Can I bring a sandwich into the dome?", "Services"),
    ("What time does the next show begin?", "Opening hours"),
    ("Is the hall accessible for wheelchairs?", "Accessibility"),
    ("Where do icy comets come from?", "The Kuiper Belt"),
    ("Which moon is bigger than all the others?", "Jupiter"),
    ("lakes of methane", "Saturn"),
    ("planet less dense than water", "Saturn"),
    ("Which spacecraft visited Neptune?", "Voyager 2"),
]


def rank_of(order, chunks, title):
    for r, i in enumerate(order, 1):
        if chunks[i].title == title:
            return r
    return None


def main():
    retriever = HybridRetriever(Path("knowledge"), cache_path=Path(".cache/embeddings.pkl"))
    chunks = retriever.load_chunks()
    model = retriever._encoder()
    if model is None:
        raise SystemExit("sentence-transformers is required for this comparison.")

    rows = {"TF-IDF": [], "Embeddings": [], "Hybrid (RRF + title boost)": []}
    for query, title in QUERIES:
        lex = tfidf_scores(query, chunks)
        dense = retriever._embedding_scores(model, query, chunks)
        fused = rrf_fuse([lex, dense])
        boost = exact_title_hits(query, chunks)
        for name, scores in (("TF-IDF", lex), ("Embeddings", dense), ("Hybrid (RRF + title boost)", fused)):
            order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
            if name.startswith("Hybrid"):
                order = [i for i in order if i in boost] + [i for i in order if i not in boost]
            rows[name].append(rank_of(order, chunks, title))

    n = len(QUERIES)
    print(f"{len(chunks)} chunks, {n} queries\n")
    print("| Method | Hit@1 | Hit@3 | Hit@8 | MRR |")
    print("|---|---|---|---|---|")
    for name, ranks in rows.items():
        h1 = sum(1 for r in ranks if r == 1)
        h3 = sum(1 for r in ranks if r and r <= 3)
        h8 = sum(1 for r in ranks if r and r <= 8)
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"| {name} | {h1}/{n} | {h3}/{n} | {h8}/{n} | {mrr:.2f} |")
    print("\nPer query (rank of the correct section):")
    for (q, t), a, b, c in zip(QUERIES, *rows.values()):
        print(f"  {a!s:>4} {b!s:>4} {c!s:>4}  {q}  -> {t}")


if __name__ == "__main__":
    main()
