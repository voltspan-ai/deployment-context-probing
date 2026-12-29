# Deployment-Context Probing

Code for *Deployment-Context Probing for Monitoring Language Models*.

An activation probe is a cheap monitor for harmful requests: one inner product on a vector the model has already computed. Probes are usually fitted, and given their threshold, on single requests with nothing around them. Deployed requests come under an operator's system prompt, and there a probe can miss more or raise more false alarms than it did in testing.

Deployment-context probing (DCP) is a training mix and a way to set the threshold:

1. **Labelled requests**, harmful and harmless. The harmless ones include hard negatives: requests that look dangerous and are not.
2. **Real traffic as harmless examples**, under system prompts, and a second copy without one at weight 0.3.
3. **Labelled requests under system prompts.**
4. **A threshold from real traffic** that is in neither the fit nor the test.

The probe is a logistic regression at the last token of the user's request. The part that matters most is placing real traffic and labelled requests under system prompts; the bare copy of the traffic is a smaller adjustment.

## What to expect

Two models, 250 runs each (50 seeds, five traffic batches), threshold at 0.5% of real traffic, system prompts the fit had not seen:

| | Qwen3-32B, layer 44 | gpt-oss-120b, layer 16 |
|---|---|---|
| Runs that meet all three targets* | 249 of 250 | 245 of 250 |
| Harmful requests found, same sources as the fit | 89% | 86% |
| Harmful requests found, a new source (Aegis 2.0) | 53% | 52% |

\* At least 80% of harmful requests found, at most 1% false alarms on real traffic, at most 5% on unseen hard negatives, each with and without a system prompt.

**Read this before using it.**

- On a new source the probe finds about half of the harmful requests. Two open 8B safety classifiers find more at the same rate of false alarms. Use a probe as a first, cheap layer, not as the only one.
- Without hard negatives in the fit it flags about 29% of them on Qwen3-32B, at a 1% threshold.
- It needs the position of the request in the message. Other text in front of the request lowers recall.
- It misses most among the requests that the model would answer.
- It was not tested against an attacker who knows the probe. Anyone who has a published probe can look for ways around it, so fit your own and keep it private.
- Set the threshold on your own traffic. A threshold from other traffic, another precision or another engine does not carry over.

## Install

```bash
pip install -e .            # fit, threshold, evaluate
pip install -e ".[extract]" # also read activations from a model
```

## Use

You bring the requests, as JSON Lines with a `prompt` field ([docs/DATA.md](docs/DATA.md) lists the sources of the paper). This repository contains no harmful prompts and no user traffic.

```bash
# training rows, and test rows with and without held-out system prompts
dcp rows --harmful harmful.jsonl --harmless harmless.jsonl --traffic traffic_train.jsonl \
         --test test.jsonl --seed 11 --out runs/rows

# activations (one GPU process; add --shard k/n to split the work)
dcp extract --config configs/qwen3-32b.json --rows runs/rows/train.jsonl         --out runs/train.npz
dcp extract --config configs/qwen3-32b.json --rows traffic_threshold.jsonl       --out runs/threshold.npz
dcp extract --config configs/qwen3-32b.json --rows runs/rows/test_prompted.jsonl --out runs/test.npz

dcp fit --train runs/train.npz --threshold-traffic runs/threshold.npz --config configs/qwen3-32b.json --out runs/probe
dcp evaluate --probe runs/probe --test runs/test.npz
```

In Python:

```python
from dcp import Probe
probe = Probe.load("runs/probe")
flags = probe.flag(activations)   # [n, width], last token of each request
```

For another model, copy a file in `configs/` and choose the layer on data that you do not test on.

## Contents

| Path | |
|---|---|
| `dcp/data.py` | the training mix and the held-out system prompts |
| `dcp/extract.py` | activation at the last token of the request |
| `dcp/fit.py`, `dcp/threshold.py` | the fit and the two thresholds |
| `dcp/evaluate.py` | flag rates, intervals, targets |
| `prompts/` | the forty written system prompts; all names in them are fictional |
| `docs/MODEL_CARD.md` | what the fitted probes are for, and what they are not for |

Tests need no model: `python -m unittest discover tests`

## Licence

Apache 2.0, see [LICENSE](LICENSE). The datasets have their own licences.
