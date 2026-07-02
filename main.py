"""Compare kNN variants on a synthetic imbalanced dataset.

Builds a 2D dataset with a large majority cluster and a small, tight
minority cluster nearby, then reports overall accuracy plus minority-class
recall for:

* plain kNN (count voting, k=7)
* distance-weighted kNN (from scratch and via scikit-learn's
  ``weights="distance"`` for cross-checking)
* dynamic-k kNN (per-instance adaptive k)

Also saves a scatter plot of the data and each model's mistakes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from knn_variants import DistanceWeightedKNN, DynamicKKNN, UniformKNN

SEED = 7
K = 7


def make_imbalanced_data(
    n_major: int = 400, n_minor: int = 24, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    major = rng.normal(loc=(0.0, 0.0), scale=1.15, size=(n_major, 2))
    # tight minority cluster sitting at the edge of the majority mass
    minor = rng.normal(loc=(2.0, 2.0), scale=0.35, size=(n_minor, 2))
    x = np.vstack([major, minor])
    y = np.array([0] * n_major + [1] * n_minor)
    return x, y


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "minority_recall": recall_score(y_true, y_pred, pos_label=1),
    }


def main() -> None:
    x, y = make_imbalanced_data()
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.3, random_state=SEED, stratify=y
    )
    n_minor_train = int((y_tr == 1).sum())
    print(
        f"train: {len(y_tr)} samples ({n_minor_train} minority) | "
        f"test: {len(y_te)} samples ({(y_te == 1).sum()} minority) | k={K}\n"
    )

    models = {
        "plain kNN (count vote)": UniformKNN(k=K).fit(x_tr, y_tr),
        "distance-weighted kNN": DistanceWeightedKNN(k=K).fit(x_tr, y_tr),
        "dynamic-k kNN": DynamicKKNN(k=K).fit(x_tr, y_tr),
    }
    sk_uniform = KNeighborsClassifier(n_neighbors=K).fit(x_tr, y_tr)
    sk_distance = KNeighborsClassifier(n_neighbors=K, weights="distance").fit(
        x_tr, y_tr
    )

    rows = []
    predictions = {}
    for name, model in models.items():
        pred = model.predict(x_te)
        predictions[name] = pred
        rows.append(evaluate(name, y_te, pred))
    rows.append(evaluate("sklearn kNN (uniform)", y_te, sk_uniform.predict(x_te)))
    rows.append(
        evaluate("sklearn kNN (weights='distance')", y_te, sk_distance.predict(x_te))
    )

    header = f"{'model':<34} {'accuracy':>9} {'minority recall':>16}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:<34} {r['accuracy']:>9.3f} {r['minority_recall']:>16.3f}"
        )

    print(
        "\nCount voting favours the majority class; both fixes recover "
        "minority recall.\nDistance weighting is one flag in scikit-learn "
        "(weights='distance', not the default);\ndynamic-k must be "
        "implemented by hand."
    )

    # plot: training data + test mistakes per from-scratch model
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, (name, pred) in zip(axes, predictions.items()):
        ax.scatter(
            x_tr[y_tr == 0, 0], x_tr[y_tr == 0, 1],
            s=12, alpha=0.35, label="majority (train)",
        )
        ax.scatter(
            x_tr[y_tr == 1, 0], x_tr[y_tr == 1, 1],
            s=22, alpha=0.9, label="minority (train)",
        )
        wrong = pred != y_te
        ax.scatter(
            x_te[wrong, 0], x_te[wrong, 1],
            marker="x", s=70, color="red", label="test mistakes",
        )
        ax.set_title(f"{name}\n({int(wrong.sum())} test mistakes)")
        ax.legend(fontsize=8)
    fig.suptitle(f"kNN variants on an imbalanced dataset (k={K})")
    fig.tight_layout()
    fig.savefig("imbalanced_knn.png", dpi=120)
    print("\nsaved imbalanced_knn.png")


if __name__ == "__main__":
    main()
