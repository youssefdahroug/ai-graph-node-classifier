"""Render demo.png: dark card with the model comparison, per-class F1 and the citation graph."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import data

HERE = os.path.dirname(os.path.abspath(__file__))
BG, FG, DIM, ACC, WARN = "#0d1117", "#e6edf3", "#8b949e", "#39d353", "#f0883e"
PALETTE = ["#58a6ff", "#39d353", "#f0883e", "#db61a2", "#a371f7", "#e3b341", "#39c5cf"]


def main():
    res = json.load(open(os.path.join(HERE, "results.json")))
    p = np.load(os.path.join(HERE, "preds.npz"))
    y, sgc, te, tr = p["y"], p["sgc"], p["test"], p["train"]
    edges = p["edges"]

    rows = [
        ("Dataset class prior", res["baselines"]["majority_class"]["dataset_prior_test_acc"], DIM),
        ("Logistic regression (no graph)", res["baselines"]["logistic_regression"]["test_acc"], DIM),
        ("MLP (no graph)", res["mlp"]["test_mean"], DIM),
        ("Graph label propagation", res["baselines"]["graph_label_propagation"]["test_acc"], DIM),
        ("GCN (2 layers)", res["gcn"]["test_mean"], WARN),
        ("SGC, 3 hops", res["sgc"]["test_mean"], ACC),
    ]

    fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
    fig.text(0.045, 0.945, "Day 11  ·  Graph Neural Network", color=FG, fontsize=25,
             fontweight="bold", ha="left")
    fig.text(0.045, 0.905,
             "Cora citation network  ·  7 paper topics predicted for 2,708 papers from 140 labels (5.2%)",
             color=DIM, fontsize=13, ha="left")
    fig.text(0.955, 0.947, "ai-graph-node-classifier", color=DIM, fontsize=11, ha="right")

    # ---- model comparison -------------------------------------------------
    ax = fig.add_axes([0.245, 0.44, 0.255, 0.40])
    ax.set_facecolor(BG)
    names = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [r[2] for r in rows][::-1]
    bars = ax.barh(names, vals, color=cols, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%",
                color=FG, fontsize=11, va="center", fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"], color=DIM, fontsize=10)
    ax.tick_params(axis="y", colors=FG, labelsize=12, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", color="#21262d", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Test accuracy on 1,000 held-out papers", color=DIM, fontsize=12, loc="left", pad=10)

    # ---- per-class F1 -----------------------------------------------------
    from sklearn.metrics import f1_score
    f1s = f1_score(y[te], sgc[te], average=None)
    ax2 = fig.add_axes([0.245, 0.10, 0.255, 0.26])
    ax2.set_facecolor(BG)
    order = np.argsort(f1s)
    labels = [data.CLASSES[i].replace("_", " ") for i in order]
    bars = ax2.barh(labels, f1s[order], color=[PALETTE[i] for i in order], height=0.6)
    for b, v in zip(bars, f1s[order]):
        ax2.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                 color=FG, fontsize=10, va="center")
    ax2.set_xlim(0, 1.0)
    ax2.set_xticks([0, 0.5, 1.0])
    ax2.set_xticklabels(["0", "0.5", "1.0"], color=DIM, fontsize=9)
    ax2.tick_params(axis="y", colors=FG, labelsize=10, length=0)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.grid(axis="x", color="#21262d", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_title("SGC F1 per topic", color=DIM, fontsize=12, loc="left", pad=8)

    # ---- citation graph ---------------------------------------------------
    ax3 = fig.add_axes([0.55, 0.09, 0.42, 0.75])
    ax3.set_facecolor(BG)
    G = nx.Graph()
    G.add_nodes_from(range(len(y)))
    G.add_edges_from(map(tuple, edges))
    pos = nx.spring_layout(G, seed=7, k=0.16, iterations=120)
    xy = np.array([pos[i] for i in range(len(y))])
    segs = np.array([[pos[a], pos[b]] for a, b in edges])
    ax3.add_collection(LineCollection(segs, colors="#30363d", linewidths=0.35, alpha=0.55, zorder=1))
    ax3.scatter(xy[:, 0], xy[:, 1], s=11, c=[PALETTE[i] for i in sgc], linewidths=0, zorder=2)
    ax3.scatter(xy[tr, 0], xy[tr, 1], s=52, facecolors="none", edgecolors="#ffffff",
                linewidths=1.3, zorder=3)
    ax3.set_xticks([]); ax3.set_yticks([])
    for s in ax3.spines.values():
        s.set_visible(False)
    ax3.set_title("Citation graph, coloured by predicted topic", color=DIM, fontsize=12,
                  loc="left", pad=10)
    ax3.text(0.0, -0.03, "white rings = the 140 papers the model was allowed to learn from",
             color=DIM, fontsize=10, transform=ax3.transAxes)

    fig.text(0.045, 0.035,
             f"2,708 papers   ·   5,429 citation links   ·   1,433 bag-of-words features   ·   "
             f"SGC test accuracy {res['sgc']['test_mean']*100:.1f}%   ·   macro F1 {f1s.mean():.3f}",
             color=DIM, fontsize=11, ha="left")

    out = os.path.join(HERE, "demo.png")
    fig.savefig(out, facecolor=BG, dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    main()
