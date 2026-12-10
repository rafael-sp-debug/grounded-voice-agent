from pathlib import Path

import pytest

from voice_agent.context import Fact, Profile, build_system_instruction
from voice_agent.facts import merge_facts
from voice_agent.retrieval import HybridRetriever
from voice_agent.retrieval.hybrid import chunk_document, rrf_fuse, split_by_size, tokenize
from voice_agent.retrieval.redaction import redact_prices

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


@pytest.fixture
def retriever():
    return HybridRetriever(KNOWLEDGE, use_embeddings=False)


def test_tokenize_ignores_accents():
    assert tokenize("Categoría") == tokenize("categoria")


def test_sections_keep_their_heading_when_split():
    body = "\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_document("doc.md", f"## Long section\n{body}")
    assert len(chunks) > 1
    assert all(c.text.startswith("## Long section") for c in chunks)


def test_no_tiny_trailing_fragment():
    text = ("long " * 170) + "\n\n" + "tiny tail"
    pieces = split_by_size(text)
    assert all(len(p.split()) >= 3 for p in pieces)


def test_rrf_prefers_consensus():
    fused = rrf_fuse([[0.9, 0.5, 0.1], [0.2, 0.8, 0.1]])
    assert fused[2] == min(fused)


@pytest.mark.parametrize("query, title", [
    ("Saturn moons", "Saturn"),
    ("hottest planet", "Venus"),
    ("Voyager 2", "Voyager 2"),
    ("When do the shows start?", "Opening hours"),
])
def test_tfidf_finds_expected_section(retriever, query, title):
    titles = [r.chunk.title for r in retriever.search(query, k=3)]
    assert title in titles


def test_exact_title_boost_disambiguates(retriever):
    assert retriever.search("tell me about Voyager 1", k=1)[0].chunk.title == "Voyager 1"


def test_price_redaction():
    out = redact_prices("General admission: $12 USD. Price: 1,250")
    assert "12" not in out and "1,250" not in out


def test_prompt_layers_and_inactive_facts():
    profile = Profile(facts=[Fact("open", "9 to 6"), Fact("old", "hidden", active=False)])
    prompt = build_system_instruction(profile)
    assert "PINNED FACTS" in prompt and "9 to 6" in prompt and "hidden" not in prompt
    assert "search_knowledge" in prompt


def test_conflicting_fact_is_held_back():
    publish, conflicts = merge_facts([Fact("hours", "9-5"), Fact("parking", "free")], [Fact("hours", "10-6")])
    assert [f.topic for f in publish] == ["parking"] and [f.topic for f in conflicts] == ["hours"]
