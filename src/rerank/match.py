"""Symmetry-aware assignment of predicted carbon resonances to analyte peaks."""

from collections import defaultdict
from dataclasses import dataclass
from math import inf, sqrt
from statistics import mean

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

WINDOWS = {"C=X": (150, 230), "sp2": (90, 170), "sp": (60, 100), "sp3": (-10, 100)}
INVALID = (inf, inf)


@dataclass(frozen=True)
class Penalties:
    type_cost: float = 100
    duplicate: float = 4
    missing: float = 100


def carbon_type(a):
    """Disjoint reporting buckets. Aromatic C-N bonds are not exocyclic C=N."""
    if any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() not in (1, 6)
        for b in a.GetBonds()
    ):
        return "C=X"
    if a.GetHybridization() == Chem.HybridizationType.SP2:
        return "sp2_quaternary" if not a.GetTotalNumHs() else "sp2_other"
    if a.GetHybridization() == Chem.HybridizationType.SP:
        return "sp"
    return "sp3_hetero" if any(n.GetAtomicNum() not in (1, 6) for n in a.GetNeighbors()) else "sp3_other"


def groups(mol):
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    by_rank = defaultdict(list)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6:
            by_rank[ranks[a.GetIdx()]].append(a.GetIdx())
    return [(ids, carbon_type(mol.GetAtomWithIdx(ids[0])).split("_")[0]) for ids in by_rank.values()]


def resonances(classes, ppm):
    return [(mean(ppm[i] for i in ids), kind) for ids, kind in classes]


def assignment(predicted, obs, penalties, windows):
    """Return peak indices and (penalized RMSE per class, worst absolute error)."""
    m, n = len(predicted), len(obs)
    if not m or m > 2 * n:
        return [], INVALID
    obs = np.asarray(obs, dtype=float)
    delta = np.array([p for p, _ in predicted])[:, None] - obs
    low, high = np.array([windows[k] for _, k in predicted]).T
    outside = (obs < low[:, None]) | (obs > high[:, None])
    cost = delta**2 + outside * penalties.type_cost
    # Start with n missing charges. Filling a first slot refunds one charge.
    # This lets the optimizer trade a missed observation against a second slot.
    slots = np.concatenate((cost - penalties.missing, cost + penalties.duplicate), axis=1)
    rows, cols = linear_sum_assignment(slots)
    peaks = cols % n
    errors = abs(delta[rows, peaks])
    used = len(set(peaks))
    total = cost[rows, peaks].sum() + (n - used) * penalties.missing + (m - used) * penalties.duplicate
    return peaks.tolist(), (sqrt(total / m), float(errors.max()))


def sorted_score(ppm, obs):
    """Plain sorted pairing is defined only when the raw lists have equal lengths."""
    if not ppm or len(ppm) != len(obs):
        return INVALID
    delta = np.sort(list(ppm.values())) - np.sort(obs)
    return float(np.sqrt(np.mean(delta**2))), float(abs(delta).max())
