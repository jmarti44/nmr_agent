from importlib.util import find_spec

import pytest

if find_spec("torch") is None:
    pytest.skip("requires ml extra", allow_module_level=True)
else:
    from bench.gnn.assess import passes
    from bench.gnn.eval_rerank import Entry, compare, evaluate_pool, merge, rank, summarize
    from src.rerank.match import WINDOWS, Penalties


@pytest.mark.parametrize(
    ("wins", "losses", "expected"),
    [
        (5, 0, "Inconclusive"),
        (6, 0, "Supports"),
        (10, 5, "Inconclusive"),
        (8, 1, "Supports"),
        (2, 2, "Falsified"),
        (0, 0, "Falsified"),
    ],
)
def test_paired_rule(wins, losses, expected):
    b = [False] * wins + [True] * losses + [False] * (50 - wins - losses)
    c = [True] * wins + [False] * (50 - wins)
    result = compare(b, c)
    assert result["verdict"] == expected
    assert (result["wins"], result["losses"], result["ties"]) == (wins, losses, 50 - wins - losses)
    if wins == 5:
        assert result["p"] == 0.0625


def test_gate():
    x = {"C=X": dict(n=1, mae=3), "sp2_quaternary": dict(n=4, mae=2)}
    assert passes(x)
    x["C=X"]["mae"] = 3.001
    assert not passes(x)


def test_pool_and_tie_breaks():
    pool = {}
    merge(pool, Entry("a", "C", "accepted", 0.7, 0.1))
    merge(pool, Entry("a", "C", "flagged", 0.95, 0.8))
    assert pool["a"] == Entry("a", "C", "accepted", 0.7, 0.8)
    b = Entry("b", "CC", "rejected", 0, 0.9)
    scores = {"a": (1, 2), "b": (1, 1)}
    assert rank([b, pool["a"]], scores, False) == ["b", "a"]
    assert rank([b, pool["a"]], scores, True) == ["a"]
    assert rank([b], scores, True) == ["b"]
    assert rank([b, pool["a"]], dict.fromkeys(scores, (1, 1)), False) == ["a", "b"]


def test_four_arms_and_empty_pool():
    class Stub:
        def predict(self, smiles, solvent):
            return {0: {"C": 15, "CO": 12, "CN": 10}[smiles]}

    pool = [
        Entry("a", "C", "accepted", 0.8, 0.1),
        Entry("b", "CO", "flagged", 0.9, 0.8),
        Entry("c", "CN", "rejected", 0, 0.3),
    ]
    a = evaluate_pool("1", pool, ([10], None), Stub(), Penalties(), WINDOWS)
    assert [a["ranks"][k][0] for k in "abcd"] == ["b", "a", "b", "c"]
    empty = evaluate_pool("2", [], ([], None), Stub(), Penalties(), WINDOWS)
    result = summarize([dict(**a, truth="b", excluded=0), dict(**empty, truth="b", excluded=0)])
    assert result["n"] == 2 and result["oracle"] == 1 and result["mean_size"] == 1.5
    assert result["paired"]["wins"] == 1 and result["paired"]["ties"] == 1
