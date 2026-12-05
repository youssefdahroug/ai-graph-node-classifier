# Graph Neural Network for Paper Topic Classification

Classifying machine learning papers into 7 topics on the Cora citation network, where only
**140 of the 2,708 papers have labels** (20 per topic). The citation graph supplies the rest.

![Demo](demo.png)

## Results (1,000 held-out papers)

| Model | Test accuracy |
| --- | --- |
| SGC, 3 propagation hops | **80.3%** (macro F1 0.795) |
| GCN, 2 layers | 76.0% (mean of 5 seeds, sd 0.1) |
| Label propagation over the citation graph | 69.4% |
| Logistic regression on word features | 56.9% |
| MLP on word features, no graph | 55.3% (mean of 5 seeds) |
| Predict the most common class | 30.8% |

Per-topic F1 for SGC: Genetic Algorithms 0.88, Probabilistic Methods 0.82, Neural Networks 0.81,
Case Based 0.81, Reinforcement Learning 0.81, Rule Learning 0.76, Theory 0.68.

The graph is worth about 25 accuracy points: the same 1,433 word features and the same 140 labels
reach 55% without the citation links and 80% with them.

## Data

Cora (McCallum et al., 2000), as distributed by [LINQS](https://linqs.org/datasets/):

- 2,708 papers, 5,429 citation links (treated as undirected)
- 1,433 binary bag-of-words features per paper
- 7 topics: Case Based, Genetic Algorithms, Neural Networks, Probabilistic Methods,
  Reinforcement Learning, Rule Learning, Theory
- Split: 20 labelled papers per topic for training (140), 500 for validation, 1,000 for test,
  fixed seed 42; the remaining 1,068 papers are unused

The graph is normalised as `D^-1/2 (A + I) D^-1/2` (self-loops added, symmetric normalisation).

## Models

- **GCN** (`model.py`): two graph convolution layers, hidden size 16, dropout 0.5,
  weight decay 5e-4, Adam at 0.01 for 300 epochs, checkpoint chosen by validation loss.
- **SGC** (`train.py`): the word features are propagated 3 hops over the normalised graph and
  a single linear layer is trained on the result. The number of hops (2-5) is chosen on the
  validation set; 3 hops won.
- **MLP**: identical capacity and training loop to the GCN, but the graph is never used.
- **Label propagation** (`baselines.py`): no learning at all, labels are diffused over the
  citation graph with alpha 0.99.

## Run

```bash
python train.py           # GCN, MLP and SGC, writes results.json  (~2 min on CPU)
python baselines.py       # feature-only and label-propagation baselines
python demo.py            # renders demo.png
python predict.py         # trains SGC and classifies papers, e.g. --paper 31336
```

`train.py` supports `--part neural`, `--part sgc`, `--only gcn` and `--seeds 0,1` to run it in
pieces, and merges into `results.json`.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Cora loader, feature normalisation, adjacency construction, fixed split |
| `model.py` | GCN and the graph-free MLP |
| `train.py` | Trains GCN, MLP and SGC, writes `results.json` |
| `baselines.py` | Class prior, logistic regression, label spreading, graph label propagation |
| `predict.py` | Trains SGC and classifies papers |
| `demo.py` | Renders `demo.png` |

## License

MIT
