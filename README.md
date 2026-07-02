# imbalanced-knn

kNN quietly fails on **imbalanced datasets**: the vote is a pure head-count
among the k nearest neighbors, so with `k = 7` a class that only has 3
training samples can *never* win — no matter how close its samples are to the
test point. This repo implements and compares the two standard fixes on a
synthetic imbalanced dataset.

## The two fixes

**1. Distance-weighted voting.** Each neighbor votes with weight `1/distance`
instead of 1. A couple of very close minority samples can now outvote several
farther majority samples. scikit-learn supports this out of the box —
`KNeighborsClassifier(weights="distance")` — but it is **not the default**, so
it must be enabled explicitly.

**2. Dynamic k (per-instance adaptive k).** For every test point:

1. Find the k nearest neighbors as usual.
2. For each class present among them, look up its *total* training count.
3. Shrink k to `k' = min(k, smallest such class count)`.
4. Majority-vote among only the `k'` nearest neighbors.

If a minority class appears in the neighborhood, k shrinks so the majority
cannot drown it out; if it doesn't, k stays large and the vote remains
holistic. This avoids the trap of globally lowering k (which throws away
neighborhood information everywhere). Mainstream libraries don't ship this
variant, so it's implemented from scratch here in NumPy.

The experiment prints overall accuracy and **minority-class recall** for plain
kNN, both fixes (from-scratch), and scikit-learn's uniform/distance-weighted
classifiers as a cross-check, plus a 3-panel scatter plot of each model's test
mistakes.

## Code map

| File | Responsibility |
|------|----------------|
| `knn_variants.py` | From-scratch `UniformKNN`, `DistanceWeightedKNN`, `DynamicKKNN` (NumPy only) |
| `main.py` | Synthetic imbalanced dataset, metric table, sklearn cross-check, mistake plot |
| `requirements.txt` | numpy, scikit-learn, matplotlib |

## Data flow

```mermaid
flowchart LR
    D[Synthetic imbalanced data<br/>400 majority / 24 minority] --> S[train/test split]
    S --> A[UniformKNN]
    S --> B[DistanceWeightedKNN]
    S --> C[DynamicKKNN]
    S --> SK[sklearn KNeighborsClassifier<br/>uniform + distance]
    A --> M[Accuracy + minority recall table]
    B --> M
    C --> M
    SK --> M
    A --> P[imbalanced_knn.png]
    B --> P
    C --> P
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected pattern: plain kNN posts high accuracy but poor minority recall
(it just predicts the majority near the boundary); the distance-weighted and
dynamic-k variants recover most of the minority recall.

## Reference

- scikit-learn `KNeighborsClassifier`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html>
