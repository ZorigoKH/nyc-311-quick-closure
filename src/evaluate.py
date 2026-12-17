"""Evaluation helpers shared by the modeling notebook.

Gain and lift follow the definition in the course's ensemble lesson: sort
requests from highest to lowest predicted chance, look at the top share (for
example 20%), and ask what share of all positives are in it (gain) and how many
times better that is than picking at random (lift).
"""

import numpy as np
from sklearn.metrics import (accuracy_score, log_loss, precision_score, recall_score,
                             roc_auc_score)


def gain_lift_at_fraction(y_true, probability, fraction=0.20):
    """Gain and lift when we take the top `fraction` of requests by predicted
    chance. Ties are shared in proportion, so a constant score gets lift 1."""
    y_true = np.asarray(y_true, dtype=float)
    probability = np.round(np.asarray(probability, dtype=float), 6)
    n_take, caught, taken = fraction * len(y_true), 0.0, 0.0
    for p in np.sort(np.unique(probability))[::-1]:
        if taken >= n_take:
            break
        group = probability == p
        share = min(1.0, (n_take - taken) / group.sum())
        caught += share * y_true[group].sum()
        taken += share * group.sum()
    gain = caught / y_true.sum()
    return gain, gain / fraction


def score_model(name, y_true, probability, threshold=0.5):
    """One row of the comparison table."""
    pred = (np.asarray(probability) >= threshold).astype(int)
    gain, lift = gain_lift_at_fraction(y_true, probability, 0.20)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "log_loss": log_loss(y_true, probability, labels=[0, 1]),
        "roc_auc": roc_auc_score(y_true, probability),
        "gain_at_20": gain,
        "lift_at_20": lift,
        "mean_predicted": float(np.mean(probability)),
        "actual_rate": float(np.mean(y_true)),
    }


def gain_curve(y_true, probability):
    """Share of requests taken (x) and share of quick closures found (y)."""
    order = np.argsort(-np.asarray(probability), kind="stable")
    actual = np.asarray(y_true, dtype=int)[order]
    x = np.arange(1, len(actual) + 1) / len(actual)
    return np.insert(x, 0, 0), np.insert(np.cumsum(actual) / actual.sum(), 0, 0)


def plot_gain_and_lift(y_true, probabilities, ax_gain, ax_lift):
    """Cumulative gain and lift curves for several models."""
    for name, prob in probabilities.items():
        x, y = gain_curve(y_true, prob)
        ax_gain.plot(x * 100, y * 100, label=name)
        ax_lift.plot(x[1:] * 100, y[1:] / x[1:], label=name)
    ax_gain.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Random")
    ax_lift.axhline(1, color="gray", linestyle="--", label="Random")
    for ax in (ax_gain, ax_lift):
        ax.axvline(20, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("Requests taken, most likely to close first (%)")
        ax.legend(fontsize=8)
    ax_gain.set_ylabel("Quick closures found (%)")
    ax_gain.set_title("Cumulative gain")
    ax_lift.set_ylabel("Lift (times better than random)")
    ax_lift.set_title("Lift")
    ax_lift.set_xlim(1, 100)
    return ax_gain, ax_lift
