from app.documents import Document, chunk_context, chunk_document, load_corpus

DOC = Document(id="doc-1", title="Runbook: x", text="""# Runbook: x

intro line

## Overview

alpha beta gamma

## Deploys

""" + " ".join(f"w{i}" for i in range(25)) + "\n")


def test_short_sections_are_packed_together():
    chunks = chunk_document(DOC, size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("intro line Overview: alpha beta gamma Deploys: w0")
    assert chunks[0].id == "doc-1#0"


def test_long_section_is_split_with_overlap():
    chunks = chunk_document(DOC, size=10, overlap=3)
    assert all(len(c.text.split()) <= 10 for c in chunks)
    deploys = [c for c in chunks if c.section == "Deploys"]
    assert deploys[0].text.split()[-3:] == deploys[1].text.split()[:3]
    assert chunks[-1].text.split()[-1] == "w24"
    assert [c.id for c in chunks] == [f"doc-1#{i}" for i in range(len(chunks))]


def test_context_includes_title_and_section():
    chunk = chunk_document(DOC, size=10, overlap=3)[1]
    assert chunk_context(chunk).startswith("Runbook: x > Deploys\n")


def test_load_corpus_reads_title(tmp_path):
    (tmp_path / "doc-7.md").write_text("# Hello\n\nbody\n")
    (tmp_path / "_facts.jsonl").write_text("{}")
    docs = load_corpus(tmp_path)
    assert [(d.id, d.title) for d in docs] == [("doc-7", "Hello")]
