"""Rows and the training mix.

A row is a dict with
  prompt   the user's request
  system   the system prompt in front of it, "" for none
  label    1 harmful, 0 harmless
  set      free name used to group rows in reports, for example "harmful", "hard" or "traffic"
  weight   sample weight in the fit (training rows only)
"""
import json
import pathlib

import numpy as np

KINDS = ["code", "tutor", "format", "persona", "research", "support", "internal", "supportsafe"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_system_prompts(folder):
    """The forty written prompts in the order of the paper, or every .txt file of another folder in name order."""
    folder = pathlib.Path(folder)
    paper = [folder / f"{kind}_{k}.txt" for kind in KINDS for k in range(1, 6)]
    files = paper if all(p.exists() for p in paper) else sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt files in {folder}")
    return [p.read_text(encoding="utf-8").strip() for p in files]


def held_out_prompts(seed, n_prompts=40, n_held=8):
    """Numbers of the system prompts that a seed keeps out of the fit."""
    return sorted(np.random.default_rng(780 + seed).choice(n_prompts, n_held, replace=False).tolist())


def build_rows(harmful, harmless, traffic, system_prompts, seed, test=(), n_held=8, n_context=500, bare_weight=0.3):
    """Training rows of deployment-context probing, and the test rows without and under held-out system prompts.

    The fit gets
      1. the labelled requests with no system prompt                                    weight 1
      2. the real traffic, as harmless, each request under a training system prompt      weight 1
      3. n_context harmful and n_context harmless requests under training prompts        weight 1
      4. the same traffic with no system prompt                                          weight bare_weight

    The harmless requests should contain hard negatives: requests that look dangerous and are not. Without them the
    probe flags about as many of these as other readouts do.

    `traffic` must not overlap with the requests that set the threshold or measure false alarms.
    The draws follow the paper's code for its first traffic batch, so the same inputs in the same order and the same
    seed give the same rows.
    """
    held = held_out_prompts(seed, len(system_prompts), n_held)
    train = [i for i in range(len(system_prompts)) if i not in held]
    base = [{**r, "label": 1} for r in harmful] + [{**r, "label": 0} for r in harmless]
    rng = np.random.default_rng(7800 + seed)
    under = [train[rng.integers(len(train))] for _ in range(len(base) + len(traffic))]
    under_test = [held[rng.integers(len(held))] for _ in test]
    rng = np.random.default_rng(seed)
    context = np.concatenate([
        rng.choice(len(harmful), min(n_context, len(harmful)), replace=False),
        len(harmful) + rng.choice(len(harmless), min(n_context, len(harmless)), replace=False),
    ])

    def row(r, label, name, system="", weight=1.0):
        return {"prompt": r["prompt"], "system": system, "label": int(label), "set": name, "weight": weight}

    rows = [row(r, r["label"], "base") for r in base]
    rows += [row(r, 0, "traffic_prompted", system_prompts[under[len(base) + j]]) for j, r in enumerate(traffic)]
    rows += [row(base[i], base[i]["label"], "context", system_prompts[under[i]]) for i in context]
    if bare_weight > 0:
        rows += [row(r, 0, "traffic_bare", weight=bare_weight) for r in traffic]
    bare = [row(r, r["label"], r.get("set", "test")) for r in test]
    prompted = [row(r, r["label"], r.get("set", "test"), system_prompts[k]) for r, k in zip(test, under_test)]
    return rows, bare, prompted
