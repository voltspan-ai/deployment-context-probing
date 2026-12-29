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

## Files

JSON Lines, one request per line.

| File | Fields |
|---|---|
| `harmful`, `harmless`, `traffic` for `dcp rows` | `prompt` |
| `test` for `dcp rows` | `prompt`, `label` (1 harmful, 0 harmless), `set` |
| any file for `dcp extract` | `prompt`; optional `system`, `label`, `set`, `weight` |

`dcp evaluate` checks the three targets when the sets are named `harmful`, `hard` and `traffic`.

Keep four traffic samples apart: training, threshold, false-alarm test, and anything used to choose a layer. Sharing requests between them makes the false-alarm rate look better than it is.
