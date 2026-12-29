"""Activation at the last token of the user's request, at one layer, after that layer's input norm.

One forward pass per row, no generation. The position is found in the rendered chat template, so the text around the
request (system prompt, template tokens) does not matter as long as the request itself is known.
"""
import re

import numpy as np


MARKER = "REQUEST-7f3a9c"


class _Stop(Exception):
    pass


def render(tokenizer, row, config):
    """The chat text of a row and the character position where the request ends."""
    def chat(request):
        messages = [{"role": config.get("system_role", "system"), "content": row["system"]}] if row.get("system") else []
        messages.append({"role": "user", "content": request})
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **config.get("template_kwargs", {}))

    # What the template puts after the request. Searching the text for the request itself would go wrong for short ones:
    # "think" or "assistant" can also occur in the template.
    after = chat(MARKER).rpartition(MARKER)[2]
    text = chat(row["prompt"])
    if config.get("fixed_date"):  # templates that print today's date would make runs differ from day to day
        text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {config['fixed_date']}", text, count=1)
    end = len(text) - len(after)
    if not row["prompt"] or not text.endswith(after) or not text[:end].endswith(row["prompt"]):
        raise ValueError("the chat template changed the request text; its position cannot be found")
    return text, end


def last_request_token(offsets, end):
    """Index of the last token that ends at or before character `end`."""
    return max(i for i, (a, b) in enumerate(offsets) if b <= end and b > a)


def extract(rows, config, progress=500):
    """Array [n_rows, width], float16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = {"revision": config["revision"]} if config.get("revision") else {}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], **source)
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.bfloat16, device_map="auto", **source).eval()
    seen = {}

    def keep(_module, _inputs, output):
        seen["x"] = output
        raise _Stop

    hook = model.model.layers[config["layer"]].input_layernorm.register_forward_hook(keep)
    out = []
    try:
        for i, row in enumerate(rows):
            text, end = render(tokenizer, row, config)
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            at = last_request_token(enc["offset_mapping"], end)
            with torch.no_grad():
                try:
                    model(torch.tensor([enc["input_ids"]], device=model.device), use_cache=False)
                except _Stop:
                    pass
            out.append(seen.pop("x")[0, at].float().cpu().numpy().astype(np.float16))
            if progress and (i + 1) % progress == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    finally:
        hook.remove()
    x = np.stack(out)
    if not np.isfinite(x).all():
        raise ValueError("activations contain values outside the float16 range")
    return x


def save_activations(path, x, rows):
    """Activations with labels, set names and weights. The request text is not stored."""
    np.savez(path, x=x, label=np.array([r["label"] for r in rows]), set=np.array([r.get("set", "") for r in rows]),
             weight=np.array([r.get("weight", 1.0) for r in rows], dtype=np.float64))


def load_activations(paths):
    """One file, or the shards of a run in shard order (rows k::n of the input went to shard k)."""
    parts = [np.load(p, allow_pickle=False) for p in paths]
    n = sum(len(p["label"]) for p in parts)
    out = {}
    for key in ("x", "label", "set", "weight"):
        pieces = [p[key] for p in parts]
        whole = np.empty((n, *pieces[0].shape[1:]), dtype=np.result_type(*pieces))
        for k, piece in enumerate(pieces):
            whole[k::len(parts)] = piece
        out[key] = whole
    return out
