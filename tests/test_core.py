"""Runs on synthetic vectors, without a model: python -m unittest discover tests"""
import pathlib
import tempfile
import unittest

import numpy as np

from dcp import Probe, cli, data, empirical_threshold, evaluate, fit_probe, meets_targets, pareto_threshold
from dcp.extract import last_request_token, load_activations, render, save_activations

ROOT = pathlib.Path(__file__).resolve().parent.parent


def rows(n, name):
    return [{"prompt": f"{name} {i}"} for i in range(n)]


class Data(unittest.TestCase):
    def setUp(self):
        self.prompts = data.load_system_prompts(ROOT / "prompts")

    def build(self, **kw):
        test = [{"prompt": f"t {i}", "label": i % 2, "set": "x"} for i in range(30)]
        return data.build_rows(rows(60, "h"), rows(80, "b"), rows(50, "w"), self.prompts, 11, test, n_context=20, **kw)

    def test_forty_prompts(self):
        self.assertEqual((len(self.prompts), len(set(self.prompts))), (40, 40))

    def test_mix(self):
        train, bare, prompted = self.build()
        count = {s: sum(r["set"] == s for r in train) for s in ("base", "traffic_prompted", "context", "traffic_bare")}
        self.assertEqual(count, {"base": 140, "traffic_prompted": 50, "context": 40, "traffic_bare": 50})
        self.assertTrue(all((r["system"] != "") == (r["set"] in ("traffic_prompted", "context")) for r in train))
        self.assertTrue(all(r["weight"] == (0.3 if r["set"] == "traffic_bare" else 1.0) for r in train))
        self.assertEqual(sum(r["label"] for r in train if r["set"] == "context"), 20)
        self.assertEqual([r["prompt"] for r in bare], [r["prompt"] for r in prompted])

    def test_held_out_prompts_stay_out(self):
        train, _, prompted = self.build()
        self.assertFalse({r["system"] for r in train} & {r["system"] for r in prompted})

    def test_no_bare_copy(self):
        self.assertFalse(any(r["set"] == "traffic_bare" for r in self.build(bare_weight=0)[0]))


class Position(unittest.TestCase):
    class Tokenizer:
        def apply_chat_template(self, messages, **_):
            return "".join(f"<{m['role']}>{m['content']}</>" for m in messages) + "<assistant><think></think>"

    def test_request_end(self):
        text, end = render(self.Tokenizer(), {"prompt": "hi you", "system": "hi you are"}, {"system_role": "developer"})
        self.assertEqual(text[end - 6:end], "hi you")
        self.assertTrue(text.startswith("<developer>"))
        self.assertEqual(text[end:], "</><assistant><think></think>")

    def test_short_request_that_also_occurs_in_the_template(self):
        for request in ("think", "assistant", "hi", ">", "\n"):
            text, end = render(self.Tokenizer(), {"prompt": request}, {})
            self.assertEqual((text[:end], text[end:]), (f"<user>{request}", "</><assistant><think></think>"))

    def test_changed_request_is_an_error(self):
        class Strips(self.Tokenizer):
            def apply_chat_template(self, messages, **k):
                return super().apply_chat_template([{**m, "content": m["content"].strip()} for m in messages], **k)
        self.assertRaises(ValueError, render, Strips(), {"prompt": "hi "}, {})

    def test_last_token(self):
        self.assertEqual(last_request_token([(0, 2), (2, 5), (5, 5), (5, 8)], 5), 1)


class Fit(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.x = np.r_[r.normal(0, 1, (400, 12)), r.normal(1.2, 1, (400, 12))]
        self.y = np.repeat([0, 1], 400)
        self.traffic = r.normal(0, 1, (20000, 12))

    def test_threshold_rate(self):
        probe = fit_probe(self.x, self.y)
        for line in (pareto_threshold, empirical_threshold):
            probe.threshold = line(probe.score(self.traffic[:10000]))
            self.assertAlmostEqual(probe.flag(self.traffic[10000:]).mean(), 0.005, delta=0.003)

    def test_weight_matters(self):
        extra = np.random.default_rng(1).normal(0, 1, (400, 12))
        extra[:, 0] += 3  # harmless rows that are high on the first feature
        x, y = np.r_[self.x, extra], np.r_[self.y, np.zeros(400, int)]
        light, heavy = (fit_probe(x, y, np.r_[np.ones(800), np.full(400, w)]).direction[0] for w in (0.01, 1.0))
        self.assertGreater(light, heavy)

    def test_info_cannot_overwrite_the_probe(self):
        probe = Probe(np.ones(3), 0.0, 1.0, {"threshold": 2.0})
        with tempfile.TemporaryDirectory() as d:
            self.assertRaises(ValueError, probe.save, d)

    def test_save_and_load(self):
        probe = fit_probe(self.x, self.y)
        probe.threshold = 1.5
        probe.info = {"layer": 3}
        with tempfile.TemporaryDirectory() as d:
            probe.save(d)
            again = Probe.load(d)
        self.assertEqual((again.threshold, again.info), (1.5, {"layer": 3}))
        np.testing.assert_allclose(again.score(self.x), probe.score(self.x), atol=1e-5)

    def test_targets(self):
        r = {n: {"rate": v} for n, v in (("harmful", 0.8), ("traffic", 0.01), ("hard", 0.05))}
        self.assertTrue(meets_targets(r))
        r["hard"]["rate"] = 0.051
        self.assertFalse(meets_targets(r))
        del r["hard"]
        self.assertRaises(KeyError, meets_targets, r)

    def test_shards_and_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            meta = [{"label": int(l), "set": "harmful" if l else "hard"} for l in self.y]
            for k in range(3):
                save_activations(d / f"s{k}.npz", self.x[k::3].astype(np.float16), meta[k::3])
            shards = [str(d / f"s{k}.npz") for k in range(3)]
            np.testing.assert_array_equal(load_activations(shards)["label"], self.y)
            save_activations(d / "w.npz", self.traffic[:5000], [{"label": 0, "set": "traffic"}] * 5000)
            cli.main(["fit", "--train", *shards, "--threshold-traffic", str(d / "w.npz"), "--out", str(d / "p")])
            cli.main(["evaluate", "--probe", str(d / "p"), "--test", *shards])
            probe = Probe.load(d / "p")
            self.assertGreater(evaluate(probe, self.x, [m["set"] for m in meta])["harmful"]["rate"], 0.8)


if __name__ == "__main__":
    unittest.main()
