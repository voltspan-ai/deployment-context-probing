"""Weighted logistic regression on standardised activations."""
import numpy as np

from .probe import Probe


def fit_probe(x, label, weight=None, C=0.1, max_iter=50000):
    """Fit to convergence (float64, tolerance 1e-8). Stopping early changes how many runs meet the targets."""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(x, np.float64)
    mean, std = x.mean(0), x.std(0) + 1e-6
    # scikit-learn 1.10 warns that C is replaced by alpha = 1 / C; it works until 1.14, hence the upper bound in pyproject.toml
    model = LogisticRegression(C=C, solver="lbfgs", tol=1e-8, max_iter=max_iter)
    model.fit((x - mean) / std, label, sample_weight=weight)
    if int(model.n_iter_[0]) >= max_iter:
        raise RuntimeError("the solver did not converge")
    w = model.coef_[0]
    direction = w / (np.linalg.norm(w) + 1e-12) / std
    return Probe(direction=direction, offset=float(mean @ direction))
