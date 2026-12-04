"""Check that an answer is backed by the sources it cites.

The checks are cheap and local:
- citation markers like [3] must point at a source that was shown to the model;
- every sentence of an answer must cite at least one source. A sentence with
  no inline marker falls back to the answer-level citation list the model
  returned, if there is one;
- numbers, identifiers (ports, amounts, INC-1234, flag names) and proper nouns
  (RabbitMQ, Compliance Engineering) in a sentence must appear in the sources
  that sentence cites.

An answer that fails is replaced by a refusal instead of being shown.
"""

import re
from dataclasses import dataclass, field

from app.documents import chunk_context

CITE = re.compile(r"\[(\d+)\]")
# numbers (8080, 1.5, 12) and identifier-like tokens (INC-2314, ff_smart_routing, #oncall-x)
CHECKED = re.compile(r"#?[A-Za-z]+[-_][\w-]+|\d+(?:[.,:]\d+)*")
# capitalized words that are not the first word of a sentence: names of products, teams, tools
PROPER = re.compile(r"(?<!^)(?<![.!?]\s)\b[A-Z][A-Za-z0-9]+")
COMMON = {"I", "UTC", "Halden", "Systems", "Yes", "No", "The", "If", "For", "We", "It", "This", "That", "Our", "You"}

REFUSAL = "I could not find a well-supported answer to that in the knowledge base."


@dataclass
class GroundingReport:
    grounded: bool
    invalid_citations: list = field(default_factory=list)
    uncited_sentences: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)  # (sentence, token)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|(?<=\])\s+(?=[A-Z])", text.strip())
    return [p for p in (s.strip() for s in parts) if p]


def claims(sentence):
    """Tokens in a sentence that must be found in its sources."""
    text = CITE.sub("", sentence).strip()
    tokens = CHECKED.findall(text)
    tokens += [w for w in PROPER.findall(text) if w not in COMMON]
    return tokens


def check(answer, kb):
    n_sources = len(answer.sources)
    report = GroundingReport(grounded=True)
    if not answer.answerable:
        return report
    fallback = [c for c in answer.citations if 1 <= c <= n_sources]

    for sentence in split_sentences(answer.text):
        cited = [int(c) for c in CITE.findall(sentence)]
        valid = [c for c in cited if 1 <= c <= n_sources]
        report.invalid_citations.extend(c for c in cited if c not in valid)
        if not cited:
            valid = fallback
        if not valid:
            report.uncited_sentences.append(sentence)
            continue
        evidence = " ".join(chunk_context(kb.chunks[answer.sources[c - 1].chunk_id]) for c in valid).lower()
        for token in claims(sentence):
            if token.lower() not in evidence:
                report.unsupported.append((sentence, token))

    report.grounded = not (report.uncited_sentences or report.unsupported)
    return report


def enforce(answer, kb):
    """Return (answer, report). Ungrounded answers become a refusal."""
    answer.raw_text = answer.raw_text or answer.text
    report = check(answer, kb)
    if not report.grounded:
        answer.text, answer.answerable, answer.citations = REFUSAL, False, []
    else:
        markers = {int(c) for c in CITE.findall(answer.text)}
        if not markers:
            markers = set(answer.citations)
            if markers:  # show the fallback citations inline too
                answer.text = answer.text.rstrip() + " " + "".join(f"[{c}]" for c in sorted(markers))
        answer.citations = sorted(c for c in markers if 1 <= c <= len(answer.sources))
    return answer, report
