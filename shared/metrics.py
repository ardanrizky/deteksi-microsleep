import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, precision_recall_fscore_support


def select_threshold(labels, scores, min_precision=0.90):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    eligible = np.flatnonzero(precision >= min_precision)
    if eligible.size:
        choice = max(eligible, key=lambda index: (recall[index], precision[index], thresholds[index]))
        return float(thresholds[choice]), "recall_at_precision"
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)]), "f1_max_fallback"


def ece(labels, scores, n_bins=10):
    """Expected calibration error with equal-width bins."""
    labels, scores = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    bins = np.digitize(scores, np.linspace(0, 1, n_bins + 1)[1:-1])
    return float(sum((bins == b).mean() * abs(labels[bins == b].mean() - scores[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def apply_temperature(scores, temperature, eps=1e-6):
    scores = np.clip(np.asarray(scores, dtype=float), eps, 1 - eps)
    return 1.0 / (1.0 + np.exp(-np.log(scores / (1 - scores)) / temperature))


def fit_temperature(labels, scores, eps=1e-6):
    """Temperature minimising validation NLL (D11)."""
    from scipy.optimize import minimize_scalar

    labels = np.asarray(labels, dtype=float)
    logits = np.log(np.clip(scores, eps, 1 - eps) / (1 - np.clip(scores, eps, 1 - eps)))
    nll = lambda t: float(np.mean(np.logaddexp(0, logits / t) - labels * logits / t))
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def summarize_validation(labels, scores, threshold, groups, *, seed=42, replicates=1000):
    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, average="binary", zero_division=0)
    rng = np.random.default_rng(seed)
    group_indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    samples = []
    for _ in range(replicates):
        chosen = rng.integers(len(group_indices), size=len(group_indices))
        indices = np.concatenate([group_indices[index] for index in chosen])
        if np.unique(labels[indices]).size == 2:
            samples.append(average_precision_score(labels[indices], scores[indices]))
    return dict(average_precision=float(average_precision_score(labels, scores)),
                average_precision_ci95=np.clip(np.quantile(samples, [0.025, 0.975]), 0, 1).tolist() if samples else None,
                bootstrap_valid=len(samples), precision=float(precision), recall=float(recall), f1=float(f1),
                confusion_matrix=confusion_matrix(labels, predicted, labels=[0, 1]).tolist())
