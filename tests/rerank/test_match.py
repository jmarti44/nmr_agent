from itertools import product
from math import inf

import pytest
from rdkit import Chem

from src.rerank.match import WINDOWS, Penalties, assignment, carbon_type, groups, resonances, sorted_score


def test_symmetry_and_carbon_types():
    m = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    assert len(groups(m)) == 9
    assert carbon_type(m.GetAtomWithIdx(1)) == "C=X"
    assert carbon_type(m.GetAtomWithIdx(4)) == "sp2_quaternary"
    assert carbon_type(m.GetAtomWithIdx(5)) == "sp2_other"
    assert carbon_type(Chem.MolFromSmiles("CO").GetAtomWithIdx(0)) == "sp3_hetero"
    g = groups(Chem.MolFromSmiles("CCC"))
    assert resonances(g, {0: 10, 1: 25, 2: 14}) == [(12, "sp3"), (25, "sp3")]


def test_slots_refund_and_constraints():
    pred = [(10, "sp3"), (11, "sp3")]
    assert assignment(pred, [10], Penalties(), WINDOWS)[1] == pytest.approx(((5 / 2) ** 0.5, 1))
    assert assignment(pred, [10, 16], Penalties(), WINDOWS)[0] == [0, 1]
    assert assignment(pred, [10, 16], Penalties(missing=1), WINDOWS)[0] == [0, 0]
    assert assignment([(100, "C=X")], [100], Penalties(), WINDOWS)[1] == (10, 0)
    assert assignment(pred * 2, [10], Penalties(), WINDOWS)[1] == (inf, inf)
    assert sorted_score({0: 11, 1: 10}, [10, 11]) == (0, 0)
    assert sorted_score({0: 11}, [10, 11]) == (inf, inf)


def test_assignment_matches_brute_force():
    pred = [(89, "sp3"), (100, "sp2"), (91, "sp2")]
    for obs in ([86, 93], [89, 101, 220], [86, 88, 92, 106]):

        def cost(idx, obs=obs):
            used = len(set(idx))
            err = 4 * (len(idx) - used) + 100 * (len(obs) - used)
            for (v, k), j in zip(pred, idx, strict=True):
                lo, hi = WINDOWS[k]
                err += (v - obs[j]) ** 2 + 100 * (not lo <= obs[j] <= hi)
            return err

        best = min(cost(ids) for ids in product(range(len(obs)), repeat=3) if len(set(ids)) > 1)
        assert assignment(pred, obs, Penalties(), WINDOWS)[1][0] ** 2 * 3 == pytest.approx(best)
