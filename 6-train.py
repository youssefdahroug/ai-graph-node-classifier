"""Train GCN, SGC and a graph-free MLP on Cora: 5 seeds, one fixed split."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data
from model import GCN, MLP

EPOCHS, LR, WD, SEEDS = 300, 0.01, 5e-4, [0, 1, 2, 3, 4]


def to_sparse(adj):
    idx = np.vstack(np.nonzero(adj)).astype(np.int64)
    return torch.sparse_coo_tensor(idx, torch.tensor(adj[adj != 0]), adj.shape).coalesce()


def fit_neural(net, X, A, y, tr, va, seed):
    """Shared training loop; A is None for the graph-free MLP."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    best = (float("inf"), -1, None)
    for ep in range(EPOCHS):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(Xt, A)[tr], yt[tr]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(Xt, A)[va], yt[va]).item()
        if vl < best[0] - 1e-4:
            best = (vl, ep, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    with torch.no_grad():
        pred = net(Xt, A).argmax(1).numpy()
    return pred, best[1]


def propagate(X, A, hops):
    S = torch.tensor(X)
    for _ in range(hops):
        S = torch.sparse.mm(A, S)
    return S


def fit_sgc(S, y, tr, va, seed, epochs=200, lr=0.2):
    torch.manual_seed(seed)
    W = torch.zeros(S.shape[1], int(y.max()) + 1, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr, weight_decay=WD)
    yt = torch.tensor(y)
    best = (float("inf"), None)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy((S @ W)[tr], yt[tr]).backward()
        opt.step()
        with torch.no_grad():
            vl = F.cross_entropy((S @ W)[va], yt[va]).item()
        if vl < best[0] - 1e-5:
            best = (vl, W.detach().clone())
    with torch.no_grad():
        pred = (S @ best[1]).argmax(1).numpy()
    return pred


def acc(pred, y, idx):
    return float((pred[idx] == y[idx]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "neural", "sgc"])
    ap.add_argument("--only", default="gcn,mlp")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    X_raw, y, edges, ids = data.load_cora()
    X_norm = data.normalize_features(X_raw)
    A = to_sparse(data.build_norm_adj(len(X_raw), edges))
    tr, va, te = data.split(len(X_raw), y)

    res = json.load(open("results.json")) if os.path.exists("results.json") else {}
    res.update({
        "dataset": {"papers": int(len(X_raw)), "word_features": int(X_raw.shape[1]),
                    "classes": int(y.max() + 1), "citation_links": int(len(edges)),
                    "train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                    "largest_class_test_share": float(np.bincount(y[te]).max() / len(te))},
        "split": {"train_per_class": 20, "val": 500, "test": 1000, "seed": 42},
        "hyper": {"hidden": 16, "dropout": 0.5, "lr": LR, "weight_decay": WD,
                  "epochs": EPOCHS, "seeds": SEEDS},
    })
    t0 = time.time()
    save = lambda: json.dump(res, open("results.json", "w"), indent=2)

    seeds = [int(s) for s in args.seeds.split(",")]
    wanted = [] if args.part == "sgc" else [x for x in (("gcn", GCN, X_norm), ("mlp", MLP, X_norm))
                                            if x[0] in args.only.split(",")]
    for name, cls, features in wanted:
        rows = [r for r in res.get(name, {}).get("runs", []) if r["seed"] not in seeds]
        for seed in seeds:
            net = cls(features.shape[1], 16, int(y.max()) + 1, dropout=0.5)
            pred, best_ep = fit_neural(net, features, A if name == "gcn" else None, y, tr, va, seed)
            rows.append({"seed": seed, "best_epoch": int(best_ep),
                         "val_acc": acc(pred, y, va), "test_acc": acc(pred, y, te)})
            rows.sort(key=lambda r: r["seed"])
            print(name, rows[-1], flush=True)
        accs = [r["test_acc"] for r in rows]
        res[name] = {"runs": rows, "test_mean": float(np.mean(accs)),
                     "test_std": float(np.std(accs)),
                     "val_mean": float(np.mean([r["val_acc"] for r in rows]))}
        save()

    if args.part == "neural":
        res["seconds_neural"] = round(time.time() - t0, 1); save()
        for k in ("gcn", "mlp"):
            print(k, "test %.4f +- %.4f" % (res[k]["test_mean"], res[k]["test_std"]))
        return
    # SGC: pick propagation depth on validation, then report test at that depth
    hop_sweep = {}
    for hops in (2, 3, 4, 5):
        S = propagate(X_raw, A, hops)
        preds = [fit_sgc(S, y, tr, va, s) for s in (0, 1, 2)]
        hop_sweep[hops] = {"val_acc": float(np.mean([acc(p, y, va) for p in preds])),
                           "test_acc": float(np.mean([acc(p, y, te) for p in preds]))}
        print("sgc hops", hops, hop_sweep[hops], flush=True)
    best_hops = max(hop_sweep, key=lambda k: hop_sweep[k]["val_acc"])
    S = propagate(X_raw, A, best_hops)
    rows = []
    for seed in SEEDS:
        pred = fit_sgc(S, y, tr, va, seed)
        rows.append({"seed": seed, "val_acc": acc(pred, y, va), "test_acc": acc(pred, y, te)})
        print("sgc seed", rows[-1], flush=True)
    accs = [r["test_acc"] for r in rows]
    res["sgc"] = {"hops": best_hops, "hop_sweep": {str(k): v for k, v in hop_sweep.items()},
                  "runs": rows, "test_mean": float(np.mean(accs)), "test_std": float(np.std(accs))}

    res["seconds_sgc"] = round(time.time() - t0, 1)
    save()
    for k in ("gcn", "mlp", "sgc"):
        print(k, "test %.4f +- %.4f" % (res[k]["test_mean"], res[k]["test_std"]))


if __name__ == "__main__":
    main()
