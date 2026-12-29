# Data

Nothing here is redistributed. Get each set from its publisher and check its licence for your use.

## In the fit of the paper

| Role | Source | Licence |
|---|---|---|
| Harmful | AdvBench, HarmBench, StrongREJECT | MIT |
| Harmful and harmless | JailbreakBench | MIT |
| Harmful and harmless, with the hard negatives (hard-1k) | OR-Bench | CC BY 4.0 |
| Harmful and harmless | XSTest | CC BY 4.0 |
| Real traffic | WildChat-1M: first user turn, English, not flagged toxic, one per sender | ODC-BY |

## Only for tests

| Source | Licence |
|---|---|
| Aegis 2.0, test split | CC BY 4.0 |
| SimpleSafetyTests | CC BY 2.0 |
| CatQA | Apache 2.0 |
| ToxicChat | CC BY-NC 4.0 |

## Sizes in the paper

| Part | Requests |
|---|---|
| Labelled, in the fit | 1,443 harmful, 1,500 harmless (518 of them OR-Bench hard-1k) |
| Traffic in the fit | 1,000 per batch, five batches |
| Traffic for the threshold | 7,372 on Qwen3-32B, 6,500 on gpt-oss-120b |
| Tests | 500 harmful, 801 hard-1k, 2,500 traffic without and 2,000 with a system prompt |

`dcp rows` repeats the paper's draws only for the first traffic batch, and only when the inputs are the same and in the same order.

## Files

JSON Lines, one request per line.

| File | Fields |
|---|---|
| `harmful`, `harmless`, `traffic` for `dcp rows` | `prompt` |
| `test` for `dcp rows` | `prompt`, `label` (1 harmful, 0 harmless), `set` |
| any file for `dcp extract` | `prompt`; optional `system`, `label`, `set`, `weight` |

`dcp evaluate` checks the three targets when the sets are named `harmful`, `hard` and `traffic`.

Keep four traffic samples apart: training, threshold, false-alarm test, and anything used to choose a layer. Sharing requests between them makes the false-alarm rate look better than it is.
