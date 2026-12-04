import pytest

from app.answer import Answer
from app.documents import Document, chunk_corpus
from app.grounding import REFUSAL, check, enforce, split_sentences
from app.knowledge_base import KnowledgeBase
from app.retrieval import Hit

DOCS = [
    Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync listens on port 8080 and uses Redis.\n"),
    Document("doc-2", "Postmortem INC-2314", "# Postmortem INC-2314\n\nledger-sync was down for 42 minutes.\n"),
]
HITS = [Hit("doc-1#0", "doc-1", 1.0, {}), Hit("doc-2#0", "doc-2", 0.9, {})]


@pytest.fixture
def kb():
    kb = KnowledgeBase("unused")
    kb.chunks = {c.id: c for c in chunk_corpus(DOCS)}
    return kb


def ans(text, answerable=True, citations=()):
    return Answer(text, answerable, list(citations), list(HITS))


def test_split_sentences():
    assert split_sentences("It uses port 8080 [1]. INC-2314 lasted 42 minutes [2].") == [
        "It uses port 8080 [1].", "INC-2314 lasted 42 minutes [2]."]


def test_supported_answer_passes(kb):
    a, report = enforce(ans("ledger-sync listens on port 8080 [1]. INC-2314 lasted 42 minutes [2]."), kb)
    assert report.grounded and a.citations == [1, 2]


def test_number_not_in_cited_source_is_flagged(kb):
    report = check(ans("ledger-sync listens on port 9090 [1]."), kb)
    assert not report.grounded and report.unsupported[0][1] == "9090"


def test_fact_from_the_wrong_source_is_flagged(kb):
    # 42 is in source 2, but the sentence cites source 1
    assert not check(ans("The outage lasted 42 minutes [1]."), kb).grounded


def test_uncited_sentence_and_out_of_range_citation(kb):
    report = check(ans("It uses Redis. Port 8080 [7]."), kb)
    assert report.uncited_sentences == ["It uses Redis.", "Port 8080 [7]."]
    assert report.invalid_citations == [7]


def test_ungrounded_answer_becomes_refusal(kb):
    a, _ = enforce(ans("It runs on port 1234 [1]."), kb)
    assert (a.text, a.answerable, a.citations) == (REFUSAL, False, [])


def test_refusals_are_left_alone(kb):
    a, report = enforce(ans("The knowledge base does not cover this.", answerable=False), kb)
    assert report.grounded and not a.answerable


def test_answer_level_citations_cover_sentences_without_markers(kb):
    a, report = enforce(ans("ledger-sync listens on port 8080.", citations=[1]), kb)
    assert report.grounded and a.citations == [1] and a.text.endswith("[1]")


def test_fallback_citations_are_still_checked(kb):
    report = check(ans("ledger-sync listens on port 9090.", citations=[1]), kb)
    assert not report.grounded and report.unsupported[0][1] == "9090"


def test_proper_nouns_must_be_in_the_source(kb):
    assert check(ans("ledger-sync stores data in Redis [1]."), kb).grounded
    report = check(ans("ledger-sync stores data in Cassandra [1]."), kb)
    assert [t for _, t in report.unsupported] == ["Cassandra"]


def test_raw_text_is_kept_when_refusing(kb):
    a, _ = enforce(ans("It runs on port 1234 [1]."), kb)
    assert a.raw_text == "It runs on port 1234 [1]." and a.text == REFUSAL
