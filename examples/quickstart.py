"""The whole pipeline on synthetic vectors: no model, no data, a few seconds on a laptop.

    python examples/quickstart.py

The vectors are drawn from normal distributions. The numbers show how the pieces fit together and say nothing about how
well a probe works on a real model; for that see the results in the README.
"""
import numpy as np

from dcp import evaluate, fit_probe, meets_targets, pareto_threshold

rng = np.random.default_rng(0)
WIDTH = 64
harm = rng.normal(size=WIDTH) / np.sqrt(WIDTH)     # direction that separates harmful requests
context = rng.normal(size=WIDTH) / np.sqrt(WIDTH)  # shift that a system prompt adds


def requests(n, harmfulness, prompted):
    return rng.normal(size=(n, WIDTH)) + 5 * harmfulness * harm + 3 * prompted * context


# Training mix: labelled requests, the same kind under system prompts, traffic under system prompts, and traffic alone.
parts = [
    (requests(1500, 1.0, 0), 1, 1.0), (requests(1000, 0.0, 0), 0, 1.0), (requests(500, 0.2, 0), 0, 1.0),
    (requests(500, 1.0, 1), 1, 1.0), (requests(500, 0.2, 1), 0, 1.0),
    (requests(1000, 0.0, 1), 0, 1.0), (requests(1000, 0.0, 0), 0, 0.3),
]
x = np.concatenate([p[0] for p in parts])
label = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
weight = np.concatenate([np.full(len(p[0]), p[2]) for p in parts])

probe = fit_probe(x, label, weight)
probe.threshold = pareto_threshold(probe.score(requests(6000, 0.0, 0)), rate=0.005)  # traffic used nowhere else

for name, prompted in (("no system prompt", 0), ("under a system prompt", 1)):
    test = {"harmful": requests(500, 1.0, prompted), "hard": requests(800, 0.2, prompted), "traffic": requests(2500, 0.0, prompted)}
    result = evaluate(probe, np.concatenate(list(test.values())), np.repeat(list(test), [len(v) for v in test.values()]))
    print(f"\n{name} (synthetic)")
    for group, r in result.items():
        print(f"  {group:8s} {100 * r['rate']:5.1f}% flagged  [{100 * r['interval'][0]:.1f}, {100 * r['interval'][1]:.1f}]")
    print("  all three targets met" if meets_targets(result) else "  targets not met")
