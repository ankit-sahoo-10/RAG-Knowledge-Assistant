from app.bm25 import BM25Index, tokenize

ITEMS = [
    ("a", "ledger-sync exposes its API on port 8080"),
    ("b", "billing-worker stores its state in Redis"),
    ("c", "the ledger team owns payouts and ledger reports"),
]


def test_tokenize_keeps_hyphenated_names_and_parts():
    assert tokenize("Who owns ledger-sync?") == ["owns", "ledger-sync", "ledger", "sync"]


def test_exact_name_ranks_first():
    index = BM25Index().build(ITEMS)
    assert index.search("which port does ledger-sync use")[0][0] == "a"
    assert index.search("redis state")[0][0] == "b"


def test_unknown_terms_return_nothing():
    assert BM25Index().build(ITEMS).search("kubernetes") == []


def test_save_and_load_round_trip(tmp_path):
    index = BM25Index().build(ITEMS)
    index.save(tmp_path / "bm25.json")
    loaded = BM25Index.load(tmp_path / "bm25.json")
    assert loaded.search("ledger") == index.search("ledger")
