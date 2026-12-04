from app.metrics import Metrics, percentile


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([5, 1, 3], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95


def test_metrics_counts_errors_and_latency():
    m = Metrics(window=3)
    for ms, status in [(10, 200), (20, 200), (30, 503), (40, 200)]:
        m.record("/ask", ms, status)
    snap = m.snapshot()["/ask"]
    assert snap["requests"] == 4 and snap["errors"] == 1
    assert snap["p50_ms"] == 30  # window keeps the last three: 20, 30, 40
