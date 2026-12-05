"""Cora citation-network loader: node features, edges, labels, and the fixed split."""
import os

import numpy as np

# the two Cora files sit in data/cora/ in this checkout, or at the repo root
DATA_DIR = next(p for p in ("data/cora", "data", ".") if os.path.exists(f"{p}/cora.content"))
CLASSES = ["Case_Based", "Genetic_Algorithms", "Neural_Networks",
           "Probabilistic_Methods", "Reinforcement_Learning", "Rule_Learning",
           "Theory"]


def load_cora(data_dir=DATA_DIR):
    ids, feats, labels = [], [], []
    with open(f"{data_dir}/cora.content") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            ids.append(parts[0])
            feats.append(np.asarray(parts[1:-1], dtype=np.float32))
            labels.append(parts[-1])
    X = np.stack(feats)
    id2idx = {pid: i for i, pid in enumerate(ids)}
    label2idx = {c: i for i, c in enumerate(CLASSES)}
    y = np.array([label2idx[l] for l in labels], dtype=np.int64)

    edges = []
    with open(f"{data_dir}/cora.cites") as f:
        for line in f:
            a, b = line.split()
            if a in id2idx and b in id2idx and a != b:
                edges.append((id2idx[a], id2idx[b]))
    edges = np.array(edges, dtype=np.int64)
    return X, y, edges, np.array(ids)


def normalize_features(X):
    """Row-normalise the binary bag-of-words so each paper sums to 1."""
    row = X.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    return X / row


def build_norm_adj(num_nodes, edges, add_self_loops=True):
    """D^-1/2 (A + I) D^-1/2 as a dense float32 matrix (2708 nodes fits easily)."""
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    A[edges[:, 0], edges[:, 1]] = 1.0
    A[edges[:, 1], edges[:, 0]] = 1.0          # citation links treated as undirected
    if add_self_loops:
        np.fill_diagonal(A, 1.0)
    d = A.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return (A * dinv[:, None]) * dinv[None, :]


def split(num_nodes, y, seed=42, n_train_per_class=20, n_val=500, n_test=1000):
    """Fixed semi-supervised split: 20 labels per class, 500 val, 1000 test."""
    rng = np.random.default_rng(seed)
    train = []
    for c in range(y.max() + 1):
        idx = np.where(y == c)[0]
        idx = idx[rng.permutation(len(idx))]
        train.extend(idx[:n_train_per_class].tolist())
    train = np.array(sorted(train), dtype=np.int64)
    rest = np.setdiff1d(np.arange(num_nodes), train)
    rest = rest[rng.permutation(len(rest))]
    val = np.array(sorted(rest[:n_val]), dtype=np.int64)
    test = np.array(sorted(rest[n_val:n_val + n_test]), dtype=np.int64)
    return train, val, test
