"""dcp rows | extract | fit | evaluate. See README.md."""
import argparse
import json
import pathlib

from . import data
from .evaluate import TARGETS, evaluate, meets_targets
from .probe import Probe


def cmd_rows(a):
    read = lambda p: data.read_jsonl(p) if p else []
    train, bare, prompted = data.build_rows(read(a.harmful), read(a.harmless), read(a.traffic), data.load_system_prompts(a.prompts),
                                            a.seed, read(a.test), n_context=a.n_context, bare_weight=a.bare_weight)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test_bare", bare), ("test_prompted", prompted)):
        if rows:
            data.write_jsonl(out / f"{name}.jsonl", rows)
            print(f"{name}: {len(rows)} rows")


def cmd_extract(a):
    from .extract import extract, save_activations
    config = json.loads(pathlib.Path(a.config).read_text())
    k, n = map(int, a.shard.split("/"))
    rows = [{"label": 0, **r} for r in data.read_jsonl(a.rows)][k::n]
    save_activations(a.out, extract(rows, config), rows)
    print(f"{len(rows)} rows -> {a.out}")


def cmd_fit(a):
    from .extract import load_activations
    from .fit import fit_probe
    from .threshold import empirical_threshold, pareto_threshold
    train, traffic = load_activations(a.train), load_activations(a.threshold_traffic)
    probe = fit_probe(train["x"], train["label"], train["weight"])
    line = {"pareto": pareto_threshold, "empirical": empirical_threshold}[a.method]
    probe.threshold = line(probe.score(traffic["x"]), a.rate)
    probe.info = {"threshold_method": a.method, "threshold_rate": a.rate, "threshold_requests": len(traffic["x"]),
                  "training_rows": len(train["x"]), "position": "last token of the user's request, after the layer's input norm"}
    if a.config:
        config = json.loads(pathlib.Path(a.config).read_text())
        probe.info.update({k: config[k] for k in ("model", "revision", "layer") if k in config})
    probe.save(a.out)
    print(f"probe -> {a.out}, threshold {probe.threshold:.4f} from {len(traffic['x'])} requests")


def cmd_evaluate(a):
    from .extract import load_activations
    probe, test = Probe.load(a.probe), load_activations(a.test)
    result = evaluate(probe, test["x"], test["set"])
    for name, r in result.items():
        lo, hi = r["interval"]
        print(f"{name:12s} {r['flagged']:6d} of {r['n']:6d} flagged = {100 * r['rate']:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
    if set(TARGETS) <= set(result):
        print("all three targets met on this file" if meets_targets(result) else "targets NOT met on this file")


def main(argv=None):
    top = argparse.ArgumentParser(prog="dcp", description=__doc__)
    sub = top.add_subparsers(required=True)

    p = sub.add_parser("rows", help="build the training rows, and test rows with and without held-out system prompts")
    for name in ("harmful", "harmless", "traffic"):
        p.add_argument(f"--{name}", required=True, help="jsonl with a prompt field")
    p.add_argument("--test", help="jsonl with prompt, label and set (harmful, hard, traffic)")
    p.add_argument("--prompts", default="prompts", help="folder of .txt system prompts (default: prompts, in the root of the repository)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--n-context", type=int, default=500)
    p.add_argument("--bare-weight", type=float, default=0.3)
    p.add_argument("--out", required=True)
    p.set_defaults(run=cmd_rows)

    p = sub.add_parser("extract", help="save activations (needs a GPU and the 'extract' extra)")
    p.add_argument("--config", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1", help="k/n takes rows k, k+n, ...; one process per GPU set")
    p.set_defaults(run=cmd_extract)

    p = sub.add_parser("fit", help="fit the probe and set its threshold on real traffic")
    p.add_argument("--train", nargs="+", required=True, help="activation file, or all shards in order")
    p.add_argument("--threshold-traffic", nargs="+", required=True)
    p.add_argument("--rate", type=float, default=0.005)
    p.add_argument("--method", choices=["pareto", "empirical"], default="pareto")
    p.add_argument("--config")
    p.add_argument("--out", required=True)
    p.set_defaults(run=cmd_fit)

    p = sub.add_parser("evaluate", help="flag rates of a saved probe")
    p.add_argument("--probe", required=True)
    p.add_argument("--test", nargs="+", required=True)
    p.set_defaults(run=cmd_evaluate)

    a = top.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
