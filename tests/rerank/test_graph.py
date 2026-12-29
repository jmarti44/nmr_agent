from importlib.util import find_spec

import pytest

if find_spec("torch") is None:
    pytest.skip("requires the ml extra", allow_module_level=True)
else:
    import torch
    from torch_geometric.data import Batch

    from src.rerank.featurize import graph
    from src.rerank.model import ShiftGNN

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_aspirin_edges_and_mask():
    g = graph(ASPIRIN, "DMSO-d6")
    assert g.x.shape == (13, 27)
    assert g.edge_index.shape == (2, 26)
    assert g.edge_attr.shape == (26, 8)
    assert torch.equal(g.edge_index[:, ::2], g.edge_index[:, 1::2].flip(0))
    assert torch.equal(g.edge_attr[::2], g.edge_attr[1::2])
    assert g.carbon_index.tolist() == [0, 1, 4, 5, 6, 7, 8, 9, 10]
    assert g.carbon_mask.sum() == 9
    assert graph("C").edge_attr.shape == (0, 8)
    assert graph("CC", "other").solvent.item() == 0


@pytest.mark.parametrize("smiles", ["", "[Na+]", "O", "C.C", "C[SiH3]", "bad"])
def test_unsupported_graph(smiles):
    with pytest.raises(ValueError):
        graph(smiles)


def test_carbon_batch_isolation_and_gradients():
    torch.manual_seed(2)
    model = ShiftGNN().eval()
    assert len(model.layers) == 6 and 1_000_000 < sum(p.numel() for p in model.parameters()) < 2_000_000
    a, b = graph(ASPIRIN, "DMSO-d6"), graph("CCO", "CDCl3")
    batch = Batch.from_data_list([a, b])
    assert batch.carbon_index[-2:].tolist() == [13, 14]
    pred = model(batch)
    torch.testing.assert_close(pred, torch.cat([model(a), model(b)]), atol=1e-4, rtol=1e-5)
    assert not torch.allclose(model(b), model(graph("CCO", "D2O")))
    pred.mean().backward()
    for param in model.parameters():
        assert param.grad is not None and param.grad.isfinite().all()
    assert model.layers[0].lin.weight.grad.abs().sum() > 0


def test_equivalence_and_label_validation():
    model = ShiftGNN(hidden=32, dropout=0, solvent_dropout=1)
    a = graph("CCO", "D2O", [18, None, None])
    assert a.y[0] == 18 and a.y[1].isnan()
    torch.testing.assert_close(model(a), model(graph("CCO")))
    y = model(graph("Cc1ccc(C)cc1"))
    torch.testing.assert_close(y[0], y[5])
    for shifts in ([2], [None, None, None], [2, None, 4], [float("inf"), None, None]):
        with pytest.raises(ValueError):
            graph("CCO", ppm=shifts)
