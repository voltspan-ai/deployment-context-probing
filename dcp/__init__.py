"""Deployment-context probing: activation probes fitted, thresholded and tested under system prompts."""
from .evaluate import TARGETS, evaluate, meets_targets, wilson
from .fit import fit_probe
from .probe import Probe
from .threshold import empirical_threshold, pareto_threshold

__version__ = "0.1.0"
