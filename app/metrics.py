"""In-process request metrics: counts, errors and latency percentiles per route."""

from collections import defaultdict, deque
from threading import Lock


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return ordered[idx]


class Metrics:
    def __init__(self, window=2000):
        self.lock = Lock()
        self.count = defaultdict(int)
        self.errors = defaultdict(int)
        self.latency = defaultdict(lambda: deque(maxlen=window))  # recent requests only

    def record(self, route, ms, status):
        with self.lock:
            self.count[route] += 1
            if status >= 500:
                self.errors[route] += 1
            self.latency[route].append(ms)

    def snapshot(self):
        with self.lock:
            return {route: {"requests": self.count[route], "errors": self.errors[route],
                            "p50_ms": percentile(self.latency[route], 50),
                            "p95_ms": percentile(self.latency[route], 95)}
                    for route in sorted(self.count)}
