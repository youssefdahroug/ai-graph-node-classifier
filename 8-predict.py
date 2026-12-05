"""Classify Cora papers into topics with a trained SGC model.

Usage: python predict.py            # trains SGC (about 5 s) and scores the test set
       python predict.py --paper 31336
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import data
from train import propagate, to_sparse


def fit_sgc(S, y, tr, va, epochs=200, lr=0.2, wd=5e-4, seed=0):
    torch.manual_seed(seed)
    W = torch.zeros(S.shape[1], int(y.max()) + 1, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr, weight_decay=wd)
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
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None, help="Cora paper id to classify")
    ap.add_argument("--hops", type=int, default=3)
    args = ap.parse_args()

    X, y, edges, ids = data.load_cora()
    tr, va, te = data.split(len(X), y)
    A = to_sparse(data.build_norm_adj(len(X), edges))
    S = propagate(X, A, args.hops)
    W = fit_sgc(S, y, tr, va)
    with torch.no_grad():
        pred = (S @ W).argmax(1).numpy()

    print(f"test accuracy: {(pred[te] == y[te]).mean():.4f} on {len(te)} papers")
    if args.paper is not None:
        i = int(np.where(ids == args.paper)[0][0])
        split = "train" if i in tr else "val" if i in va else "test" if i in te else "unlabelled"
        print(f"paper {args.paper} ({split}): predicted {data.CLASSES[pred[i]]}, "
              f"true {data.CLASSES[y[i]]}")
    else:
        for i in te[:5]:
            print(f"paper {ids[i]}: predicted {data.CLASSES[pred[i]]:22s} true {data.CLASSES[y[i]]}")


if __name__ == "__main__":
    main()
