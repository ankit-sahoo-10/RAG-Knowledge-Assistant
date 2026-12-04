"""Answer a question from retrieved chunks with Gemini, citing sources."""

import json
from dataclasses import dataclass, field

from app.documents import chunk_context

SYSTEM = """You answer questions for Halden Systems employees using only the numbered sources.
Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After every sentence, cite the sources it relies on like [1] or [2][3].
- If the sources do not contain the answer, set "answerable" to false and say briefly that the
  knowledge base does not cover it.
- Keep the answer short: one to three sentences."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "answerable": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "answerable", "citations"],
}


@dataclass
class Answer:
    text: str
    answerable: bool
    citations: list = field(default_factory=list)  # source numbers, 1-based
    sources: list = field(default_factory=list)  # the hits shown to the model
    raw_text: str = ""  # the model's text before the grounding check


def build_prompt(question, hits, kb):
    blocks = [f"[{n}] (doc {h.doc_id})\n{chunk_context(kb.chunks[h.chunk_id])}"
              for n, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


TRANSIENT = (429, 500, 503)


class GeminiAnswerer:
    def __init__(self, client, model, retries=2, sleep=None):
        import time

        self.client, self.model, self.retries = client, model, retries
        self.sleep = sleep or time.sleep

    def _generate(self, prompt):
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM, temperature=0,
            response_mime_type="application/json", response_json_schema=SCHEMA)
        for attempt in range(self.retries + 1):
            try:
                return self.client.models.generate_content(model=self.model, contents=prompt, config=config)
            except errors.APIError as exc:
                # short backoff only: a user is waiting on this request
                if exc.code not in TRANSIENT or attempt == self.retries:
                    raise
                self.sleep(1.0 * 2 ** attempt)

    def answer(self, question, hits, kb):
        if not hits:
            return Answer("The knowledge base has nothing on this.", False, [], [])
        resp = self._generate(build_prompt(question, hits, kb))
        data = json.loads(resp.text)
        return Answer(data["answer"].strip(), bool(data["answerable"]),
                      [int(c) for c in data.get("citations", [])], hits)
