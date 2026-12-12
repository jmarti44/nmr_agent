"""Heavy-atom graphs in parser order. Labels are aligned to that same SMILES, never re-sorted."""

import torch
from rdkit import Chem
from torch_geometric.data import Data

from src.schemas import Solvent
from src.verify.chem import parse_smiles

SOLVENTS = ("unknown", *(s.value for s in Solvent if s != Solvent.OTHER))
ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53)
HYBRIDS = (
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
)
BONDS = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
STEREO = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)


def atom_features(a):
    return [
        *(a.GetAtomicNum() == z for z in ELEMENTS),
        a.GetDegree(),
        a.GetFormalCharge(),
        *(a.GetHybridization() == h for h in HYBRIDS),
        a.GetIsAromatic(),
        a.GetTotalNumHs(),
        a.IsInRing(),
        *(a.IsInRingSize(n) for n in range(3, 9)),
        a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW,
        a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    ]


NODE_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
EDGE_DIM = len(BONDS) + 2 + len(STEREO)


def graph(smiles: str, solvent: str | None = None, ppm: list[float | None] | None = None) -> Data:
    parsed, reason = parse_smiles(smiles)
    if parsed is None:
        raise ValueError(reason)
    mol = Chem.RemoveAllHs(parsed.mol)
    atoms = list(mol.GetAtoms())
    if parsed.fragments != 1 or any(a.GetAtomicNum() not in ELEMENTS for a in atoms):
        raise ValueError("expected a single supported molecule")
    mask = torch.tensor([a.GetAtomicNum() == 6 for a in atoms], dtype=torch.bool)
    if not mask.any():
        raise ValueError("no carbon atoms")
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        feat = [
            *(b.GetBondType() == t for t in BONDS),
            b.GetIsConjugated(),
            b.IsInRing(),
            *(b.GetStereo() == s for s in STEREO),
        ]
        edges.extend([(i, j), (j, i)])
        attrs.extend([feat, feat])
    data = Data(
        x=torch.tensor([atom_features(a) for a in atoms], dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
        edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, EDGE_DIM),
        solvent=torch.tensor([SOLVENTS.index(solvent) if solvent in SOLVENTS else 0]),
        carbon_mask=mask,
        carbon_index=mask.nonzero().flatten(),
    )
    if ppm is not None:
        if len(ppm) != len(atoms) or any(
            v is not None and (not mask[i] or not -10 <= v <= 240) for i, v in enumerate(ppm)
        ):
            raise ValueError("invalid atom-aligned labels")
        # PyG increments carbon_index by num_nodes when batching. y is already carbon-only.
        data.y = torch.tensor([float("nan") if v is None else v for v in ppm], dtype=torch.float32)[mask]
        if not data.y.isfinite().any():
            raise ValueError("missing all carbon labels")
    return data
