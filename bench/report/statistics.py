"""Uncertainty estimates used in the report (bootstrap intervals, paired tests)."""
import numpy as np
from scipy.stats import binomtest

RESAMPLES = 10000
SEED = 20261230


def mean_with_interval(values: list) -> dict:
    """Mean with a 95% percentile-bootstrap confidence interval over items."""
    data = np.asarray(values, dtype=float)
    generator = np.random.default_rng(SEED)
    indices = generator.integers(0, len(data), size=(RESAMPLES, len(data)))
    means = data[indices].mean(axis=1)
    return {
        "mean": float(data.mean()), "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)), "n": int(len(data)),
    }


def paired_difference(first: list, second: list) -> dict:
    """Mean of (first - second) over the same items, bootstrap 95% CI and two-sided p-value."""
    differences = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    generator = np.random.default_rng(SEED)
    indices = generator.integers(0, len(differences), size=(RESAMPLES, len(differences)))
    means = differences[indices].mean(axis=1)
    p_value = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "difference": float(differences.mean()), "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)), "p_value": float(min(1.0, p_value)), "n": int(len(differences)),
    }


def mcnemar_exact(first: list, second: list) -> dict:
    """Exact McNemar test for two binary outcomes on the same items."""
    only_first = sum(1 for a, b in zip(first, second) if a and not b)
    only_second = sum(1 for a, b in zip(first, second) if b and not a)
    discordant = only_first + only_second
    p_value = binomtest(only_first, discordant, 0.5).pvalue if discordant else 1.0
    return {"only_first": only_first, "only_second": only_second, "p_value": float(p_value)}
