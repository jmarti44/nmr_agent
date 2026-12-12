"""Optional offline model. Forward returns one ppm value per carbon in graph order."""

import torch
from torch import nn
from torch_geometric.nn import GINEConv

from src.rerank.featurize import EDGE_DIM, NODE_DIM, SOLVENTS


class ShiftGNN(nn.Module):
    def __init__(self, hidden=320, dropout=0.1, solvent_dropout=0.1):
        super().__init__()
        self.encoder = nn.Linear(NODE_DIM, hidden)
        self.solvent = nn.Embedding(len(SOLVENTS), hidden)
        self.solvent_dropout = solvent_dropout
        self.layers = nn.ModuleList(
            GINEConv(
                nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                edge_dim=EDGE_DIM,
            )
            for _ in range(6)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

    def forward(self, data):
        tokens = data.solvent
        if self.training and self.solvent_dropout:
            tokens = tokens.masked_fill(
                torch.rand(tokens.shape, device=tokens.device) < self.solvent_dropout, 0
            )
        context = self.solvent(tokens)
        if data.batch is not None:
            context = context.index_select(0, data.batch)
        x = self.encoder(data.x) + context
        for conv, norm in zip(self.layers, self.norms, strict=True):
            update = conv(x, data.edge_index, data.edge_attr)
            x = norm(x + self.dropout(update.relu()))
        # Fixed affine scale keeps initial outputs in ppm units without fitting dataset statistics.
        return 80.0 + 50.0 * self.head(x.index_select(0, data.carbon_index)).flatten()
