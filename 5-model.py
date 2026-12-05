"""Graph models for semi-supervised node classification on Cora."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    """Two-layer graph convolutional network (Kipf & Welling, 2017)."""

    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.w1 = nn.Linear(in_dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x, adj):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = torch.sparse.mm(adj, F.relu(self.w1(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.w2(h)


class MLP(nn.Module):
    """Same capacity and training loop as the GCN, but the graph is never used."""

    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, out_dim)

    def forward(self, x, adj=None):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.w1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.w2(h)
