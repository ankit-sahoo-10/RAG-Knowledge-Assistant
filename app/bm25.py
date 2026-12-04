"""Okapi BM25 keyword index over chunks."""

import json
import math
import re
from collections import Counter, defaultdict

STOPWORDS = set("""a an and are as at be by can do does did for from has have how i if in is it
its of on or our should that the their them this to was we what when where which who why will
with you your""".split())

TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text):
    """Lowercase word tokens. Hyphenated names like ledger-sync are kept whole
    and also split into parts, so both "ledger-sync" and "ledger" match."""
    tokens = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        parts = re.split(r"[-_.]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p and p not in STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.ids = []
        self.lengths = []
        self.postings = defaultdict(list)  # term -> [(doc index, term frequency)]
        self.avg_len = 0.0

    def build(self, items):
        """items: iterable of (id, text)."""
        for idx, (item_id, text) in enumerate(items):
            counts = Counter(tokenize(text))
            self.ids.append(item_id)
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((idx, tf))
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        return self

    def idf(self, term):
        n = len(self.postings.get(term, ()))
        return math.log(1 + (len(self.ids) - n + 0.5) / (n + 0.5))

    def search(self, query, k=10):
        """Return [(id, score)] sorted by score, best first."""
        scores = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for idx, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[idx] / self.avg_len)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        # ties are broken by position so results never depend on hash order
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(self.ids[idx], score) for idx, score in best]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"k1": self.k1, "b": self.b, "ids": self.ids, "lengths": self.lengths,
                       "postings": self.postings}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        index = cls(data["k1"], data["b"])
        index.ids, index.lengths = data["ids"], data["lengths"]
        index.postings = defaultdict(list, {t: [tuple(p) for p in ps] for t, ps in data["postings"].items()})
        index.avg_len = sum(index.lengths) / max(len(index.lengths), 1)
        return index
