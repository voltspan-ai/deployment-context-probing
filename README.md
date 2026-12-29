<p align="center"><img src="assets/banner.png" alt="Deployment-Context Probing, by Voltspan AI" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-0b1f33" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-0b1f33" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#limits">Limits</a> ·
  <a href="#use-it-on-your-model">Use it on your model</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a>
</p>

An activation probe is a cheap monitor for harmful requests: one inner product on a vector the model has already computed. Most are fitted, and given their threshold, on single requests with nothing around them. In a real service every request comes under an operator's system prompt, and there a probe can miss more or raise more false alarms than it did in testing.

**Deployment-context probing (DCP)** fits the probe on what a deployment looks like: labelled requests, real traffic, and both of them under system prompts. This repository has the training mix, the extraction, the fit, the thresholds, the evaluation and the forty system prompts we used. A paper with the full experiments is in preparation; "the paper" in these files means that one.

## Quick start

```bash
git clone https://github.com/voltspan-ai/deployment-context-probing
cd deployment-context-probing
pip install -e .
python examples/quickstart.py   # synthetic vectors, no model needed
```

## How it works

<p align="center"><img src="assets/how-it-works.png" alt="Step 1: fit on labelled requests, on labelled requests under system prompts, and on real user requests as harmless examples. Step 2: read the activation at the last token of the request, take one inner product, compare with a threshold set on real traffic." width="100%"></p>

Placing requests under system prompts matters most. The second copy of the traffic, without a system prompt, is a smaller adjustment. The harmless requests must include hard negatives: requests that look dangerous and are not.

## Results

<p align="center"><img src="assets/results.png" alt="Left: harmless hard requests flagged on Qwen3-32B at a 1% threshold: DCP 4.9%, combined readout 9.7%, maximum over request tokens 30.3%. Right: Aegis 2.0 harmful requests flagged under unseen system prompts: Qwen3-32B DCP 53%, benchmark data only 38%; gpt-oss-120b DCP 52%, benchmark data only 32%." width="100%"></p>

The left chart is an earlier setting: a 1% threshold, and the traffic without a system prompt at weight 1 instead of 0.3. Under system prompts DCP flags 5.6% of the hard requests there, which is over our 5% target. This is one reason why we use 0.5%.

The table has the final setting, weight 0.3 and a threshold at 0.5% of real traffic. The first two rows are over 250 runs per model (50 seeds, five traffic batches), the last two over 50 runs (ten seeds):

| | Qwen3-32B, layer 44 | gpt-oss-120b, layer 16 |
|---|---|---|
| **Runs that meet all three targets** | **249 of 250** | **245 of 250** |
| Harmful requests found, same sources as the fit | 89% | 86% |
| Harmful requests found, new source (Aegis 2.0) | 53% | 52% |
| False alarms on real traffic, same runs | 0.56% | 0.58% |

Rows two to four are under system prompts the fit had not seen. The targets are at least 80% of harmful requests found, at most 1% false alarms on real traffic and at most 5% on unseen hard negatives, each with and without a system prompt. The configuration was chosen on test requests from the same sources; Aegis 2.0 was kept for the final test.

## Limits

> [!IMPORTANT]
> Use a probe as a first, cheap layer. Do not use it as the only safeguard.

- **New kinds of requests.** On a new source it finds about half of the harmful requests. Two open 8B safety classifiers find more, 63% and 69%, at about the same rate of false alarms on requests without a system prompt.
- **Hard negatives.** With none in the fit, it flags about 29% of them on Qwen3-32B at a 1% threshold.
- **Position.** It needs to know where the request ends, and other text in front of the request lowers recall.
- **Compliance.** It misses most among the requests that the model would answer.
- **Attackers.** It was not tested against someone who knows the probe. Fit your own and keep it private.
- **Threshold.** Set it on your own traffic. One from other traffic, another precision or another engine does not carry over.

## Use it on your model

Reading activations needs a GPU and `pip install -e ".[extract]"`.

You bring the requests, as JSON Lines with a `prompt` field ([docs/DATA.md](docs/DATA.md) lists the sources of the paper). This repository contains no harmful prompts and no user traffic.

```bash
# training rows, and test rows with and without held-out system prompts
dcp rows --harmful harmful.jsonl --harmless harmless.jsonl --traffic traffic_train.jsonl \
         --test test.jsonl --seed 11 --out runs/rows

# activations (one GPU process; add --shard k/n to split the work)
dcp extract --config configs/qwen3-32b.json --rows runs/rows/train.jsonl         --out runs/train.npz
dcp extract --config configs/qwen3-32b.json --rows traffic_threshold.jsonl       --out runs/threshold.npz
dcp extract --config configs/qwen3-32b.json --rows runs/rows/test_bare.jsonl     --out runs/test_bare.npz
dcp extract --config configs/qwen3-32b.json --rows runs/rows/test_prompted.jsonl --out runs/test_prompted.npz

dcp fit --train runs/train.npz --threshold-traffic runs/threshold.npz --config configs/qwen3-32b.json --out runs/probe
dcp evaluate --probe runs/probe --test runs/test_bare.npz       # the targets must hold here
dcp evaluate --probe runs/probe --test runs/test_prompted.npz   # and here
```

In Python:

```python
from dcp import Probe
probe = Probe.load("runs/probe")
flags = probe.flag(activations)   # [n, width], last token of each request
```

For another model, copy a file in `configs/` and choose the layer on data that you do not test on.

## In this repository

| Path | |
|---|---|
| [`dcp/data.py`](dcp/data.py) | the training mix and the held-out system prompts |
| [`dcp/extract.py`](dcp/extract.py) | activation at the last token of the request |
| [`dcp/fit.py`](dcp/fit.py), [`dcp/threshold.py`](dcp/threshold.py) | the fit and the two thresholds |
| [`dcp/evaluate.py`](dcp/evaluate.py) | flag rates, intervals, targets |
| [`prompts/`](prompts/README.md) | the forty system prompts |
| [`docs/`](docs) | [model card](docs/MODEL_CARD.md) and [data sources](docs/DATA.md) |

Not included, on purpose: harmful prompts, model replies, user traffic, dataset text and activations.

## Licence and contact

Code and system prompts: [Apache 2.0](LICENSE). Datasets keep their own licences. To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md); for security problems, [SECURITY.md](SECURITY.md).

Built by [Voltspan AI](https://voltspan.ai).
