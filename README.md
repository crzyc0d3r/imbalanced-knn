# Nearest neighbors with imbalanced classes

Compare uniform voting, distance-weighted voting and an adaptive
neighborhood size on an imbalanced binary classification task. In a
seven-neighbor vote, three votes can never form a majority. Distance
weighting can change the outcome when the minority points are closest.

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

The neighborhood shrinks only when a represented class has fewer than
`k` samples in the entire training set. The default stratified split has
more than seven training examples in both classes, so dynamic k keeps
all seven neighbors. This makes it a useful control for the distance
weighting experiment.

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

![Nearest neighbors with imbalanced classes · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Compare the minority recall column with overall accuracy. Under the
default split, uniform and dynamic-k voting use the same neighborhood.
Look at the distance-weighted rows to see how proximity changes the vote.

## Reference

- scikit-learn `KNeighborsClassifier`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html>
