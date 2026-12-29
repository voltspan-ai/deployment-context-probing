"""Thresholds at a fixed false-alarm rate, set on scores of real traffic without a system prompt.

The traffic must not overlap with the training rows or with the requests that measure false alarms. The paper uses about
4,500 requests or more.
"""
import numpy as np


def empirical_threshold(scores, rate=0.005):
    scores = np.sort(np.asarray(scores, np.float64))[::-1]
    return float(scores[int(round(rate * len(scores)))])


def pareto_threshold(scores, rate=0.005, tail=0.1):
    """Quantile of a generalised Pareto distribution fitted to the scores above their (1 - tail) quantile."""
    from scipy.stats import genpareto

    scores = np.asarray(scores, np.float64)
    start = np.quantile(scores, 1 - tail)
    excess = scores[scores > start] - start
    shape, _, scale = genpareto.fit(excess, floc=0)
    share = len(excess) / len(scores)
    if abs(shape) > 1e-6:
        return float(start + scale / shape * ((rate / share) ** (-shape) - 1))
    return float(start - scale * np.log(rate / share))
