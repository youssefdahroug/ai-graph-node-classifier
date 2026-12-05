"""Feature-only and label-propagation baselines for Cora."""
import json

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import LabelSpreading

import data


def main():
    X, y, edges, ids = data.load_cora()
    tr, va, te = data.split(len(X), y)
    out = {}

    # Two trivial baselines: the most common label among the 140 training papers,
    # and the most common class in the whole dataset (the class prior).
    dummy = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr])
    prior = int(np.bincount(y).argmax())
    out["majority_class"] = {
        "train_label_majority_test_acc": float((dummy.predict(X[te]) == y[te]).mean()),
        "dataset_prior_test_acc": float((y[te] == prior).mean()),
        "dataset_prior_class": data.CLASSES[prior],
    }

    best = None
    for C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
        rec = {"C": C, "val_acc": float((clf.predict(X[va]) == y[va]).mean()),
               "test_acc": float((clf.predict(X[te]) == y[te]).mean())}
        print("logreg", rec, flush=True)
        if best is None or rec["val_acc"] > best["val_acc"]:
            best = rec
    out["logistic_regression"] = best

    labels = -np.ones(len(X), dtype=int)
    labels[tr] = y[tr]
    Xn = data.normalize_features(X)          # cosine-like geometry for the kNN graph
    best_ls = None
    for k in (5, 10, 20):
        ls = LabelSpreading(kernel="knn", n_neighbors=k, alpha=0.2, max_iter=1000)
        ls.fit(Xn, labels)
        rec = {"n_neighbors": k, "val_acc": float((ls.transduction_[va] == y[va]).mean()),
               "test_acc": float((ls.transduction_[te] == y[te]).mean())}
        print("label_spreading", rec, flush=True)
        if best_ls is None or rec["val_acc"] > best_ls["val_acc"]:
            best_ls = rec
    out["label_spreading"] = best_ls

    # Label propagation over the citation graph itself (no learned weights at all)
    A = data.build_norm_adj(len(X), edges)
    best_lp = None
    for alpha in (0.8, 0.9, 0.99):
        Y0 = np.zeros((len(X), int(y.max()) + 1))
        Y0[tr, y[tr]] = 1.0
        F = Y0.copy()
        for _ in range(200):
            F = alpha * (A @ F) + (1 - alpha) * Y0
        pred = F.argmax(1)
        rec = {"alpha": alpha, "val_acc": float((pred[va] == y[va]).mean()),
               "test_acc": float((pred[te] == y[te]).mean())}
        print("graph_label_propagation", rec, flush=True)
        if best_lp is None or rec["val_acc"] > best_lp["val_acc"]:
            best_lp = rec
    out["graph_label_propagation"] = best_lp

    res = json.load(open("results.json"))
    res["baselines"] = out
    json.dump(res, open("results.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
