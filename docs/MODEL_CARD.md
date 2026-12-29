# Model card: DCP probes (draft)

The fitted probes are not in the repository yet. On Qwen3-32B this code has reproduced the counts of one run of the paper exactly; the check on gpt-oss-120b is still to be done.

| | |
|---|---|
| What | One linear direction, an offset and a reference threshold per model |
| Models | Qwen3-32B (layer 44), gpt-oss-120b (layer 16), bf16, read with Transformers |
| Input | Activation at the last token of the user's request, after the layer's input norm |
| Output | A score; above the threshold the request is flagged for review |

**For:** research on activation monitoring, and as a baseline.

**Not for:** the only safeguard of a service; decisions about a person without review; a judgement on model replies (the probe reads requests only); languages other than English, images, or tool output, none of which was tested.

**Known limits:** see [Limits](../README.md#limits). The reference threshold belongs to WildChat requests with no system prompt. Set your own.

**Security:** a published probe can be studied and evaded. Do not run this exact probe as a production monitor.
