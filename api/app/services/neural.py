"""FLAN-T5-base inference with a frozen low rank update. No intent shortcuts."""

import torch
from safetensors.torch import load_file


@torch.no_grad()
def apply_update(model, path):
    weights = load_file(str(path), device="cpu")
    layers = {k: m for k, m in model.named_modules() if k.endswith((".q", ".v"))}
    if len(layers) != 72 or len(weights) != 2 * len(layers):
        raise ValueError("Incomplete mapper adapter")
    for name, module in layers.items():
        a, b = [weights[f"{name}.lora_{x}.default.weight"] for x in ("A", "B")]
        if a.shape != (16, module.in_features) or b.shape != (module.out_features, 16):
            raise ValueError("Invalid mapper adapter dimensions")
        # LoRA alpha 32, rank 16. The base weights are never modified on disk.
        module.weight.add_((b @ a).to(module.weight), alpha=2.0)


@torch.inference_mode()
def decode(model, tokenizer, texts):
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    if batch.input_ids.shape[1] > 512:
        raise ValueError("Mapping input exceeds 512 tokens")
    outputs = model.generate(
        **batch.to(model.device), max_new_tokens=128, num_beams=1, do_sample=False
    )
    return tokenizer.batch_decode(
        outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def parse(text):
    """Preserve the model decision verbatim. No repair, command matching or default route."""
    import json

    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not (
        isinstance(values, list)
        and 1 <= len(values) <= 5
        and all(isinstance(s, str) and s.strip() for s in values)
    ):
        return None
    return {"operation": values[0], "arguments": values[1:]}


def adapter_file(cache, client, bucket, prefix):
    from pathlib import Path
    from hashlib import sha256
    import os
    from tempfile import NamedTemporaryFile

    digest = Path(__file__).with_name("meeting.sha256").read_text().strip()
    if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid mapper checkpoint pin")
    folder = Path(cache) / "meeting"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / (digest + ".safetensors")
    if not file.exists():
        key = f"{prefix.strip('/')}/meeting-{digest}/adapter.safetensors"
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
        try:
            client().download_file(bucket, key, str(tmp))
            if sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError("Downloaded mapper weights do not match pin")
            os.replace(tmp, file)
        finally:
            tmp.unlink(missing_ok=True)
    if sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("Cached mapper weights do not match pin")
    return file
