"""Load corpus documents and split them into chunks for indexing."""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc id>#<n>"
    doc_id: str
    title: str
    section: str
    text: str


def load_corpus(directory):
    """Read every markdown file in `directory`. The first "# " line is the title."""
    docs = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text()
        first = text.splitlines()[0] if text else ""
        title = first[2:].strip() if first.startswith("# ") else path.stem
        docs.append(Document(id=path.stem, title=title, text=text))
    return docs


def _sections(text):
    """Split markdown into (heading, body) pairs on "## " headings."""
    sections = []
    heading, lines = "", []
    for line in text.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            if any(l.strip() for l in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def _windows(words, size, overlap):
    start = 0
    while True:
        yield words[start:start + size]
        if start + size >= len(words):
            return
        start += size - overlap


def chunk_document(doc, size=120, overlap=30):
    """Split a document into chunks of at most `size` words.

    Short neighbouring sections are packed into one chunk; a section longer
    than `size` is cut into overlapping windows. Each chunk keeps the document
    title and the name of the section it starts in, so a chunk read on its own
    still says what it is about.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces = []  # (section, words), each at most `size` words
    for heading, body in _sections(doc.text):
        words = re.split(r"\s+", body)
        if heading:
            words = [f"{heading}:"] + words
        pieces.extend((heading, w) for w in _windows(words, size, overlap))

    chunks, section, current = [], "", []

    def flush():
        if current:
            chunks.append(Chunk(id=f"{doc.id}#{len(chunks)}", doc_id=doc.id, title=doc.title,
                                section=section, text=" ".join(current)))

    for heading, words in pieces:
        if current and len(current) + len(words) > size:
            flush()
            current = []
        if not current:
            section = heading
        current = current + words
    flush()
    return chunks


def chunk_corpus(docs, size=120, overlap=30):
    return [c for d in docs for c in chunk_document(d, size, overlap)]


def chunk_context(chunk):
    """Text that gets indexed: title and section in front of the chunk body."""
    header = chunk.title if not chunk.section else f"{chunk.title} > {chunk.section}"
    return f"{header}\n{chunk.text}"
