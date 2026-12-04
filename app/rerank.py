"""Re-rank retrieved candidates.

`CoverageReranker` runs locally: it rewards chunks that contain more of the
question's informative terms (weighted by IDF), especially in the title, and
combines that with the fused retrieval score.

`GeminiReranker` asks the model to order the candidates. It costs one LLM call
per question, so it is optional.
"""

import json

from app.bm25 import tokenize
from app.documents import chunk_context


class CoverageReranker:
    def __init__(self, kb, weight=1.0, title_weight=0.5):
        self.kb, self.weight, self.title_weight = kb, weight, title_weight

    def _coverage(self, terms, tokens):
        terms = sorted(terms)  # fixed summation order keeps scores reproducible
        total = sum(self.kb.bm25.idf(t) for t in terms) or 1.0
        return sum(self.kb.bm25.idf(t) for t in terms if t in tokens) / total

    def rerank(self, query, hits, k):
        terms = set(tokenize(query))
        if not hits or not terms:
            return hits[:k]
        top = max(h.score for h in hits) or 1.0
        for hit in hits:
            chunk = self.kb.chunks[hit.chunk_id]
            body = set(tokenize(chunk_context(chunk)))
            title = set(tokenize(chunk.title))
            hit.score = (hit.score / top
                         + self.weight * self._coverage(terms, body)
                         + self.title_weight * self._coverage(terms, title))
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))[:k]


class GeminiReranker:
    def __init__(self, kb, client, model):
        self.kb, self.client, self.model = kb, client, model

    def rerank(self, query, hits, k):
        from google.genai import types

        listing = "\n\n".join(f"[{i}] {chunk_context(self.kb.chunks[h.chunk_id])[:700]}"
                              for i, h in enumerate(hits))
        prompt = (f"Question: {query}\n\nPassages:\n{listing}\n\n"
                  "Return the passage numbers that help answer the question, most useful first.")
        schema = {"type": "object", "properties": {"order": {"type": "array", "items": {"type": "integer"}}},
                  "required": ["order"]}
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_json_schema=schema, temperature=0))
        order = [i for i in json.loads(resp.text).get("order", []) if 0 <= i < len(hits)]
        seen = list(dict.fromkeys(order))
        rest = [i for i in range(len(hits)) if i not in seen]
        return [hits[i] for i in seen + rest][:k]
