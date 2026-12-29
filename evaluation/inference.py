"""Run the adapted and unadapted FLAN-T5 model over all nine endpoints."""
import argparse
from pathlib import Path
import subprocess
import sys
from checkpoints import HERE, prepare, read, save_rows, write, digest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--intent", type=Path, help="intent.jsonl from a fresh thesis-bert run")
args = prepare(parser)
if args.download_only:
    sys.exit(0)

import torch
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer

sys.path.insert(0, str(HERE.parent/"api/app/services"))
sys.path.insert(0, str(HERE/"holdout"))
from neural import apply_update, decode
from cases import make

data = HERE/"holdout"
rows = read(data/"holdout.jsonl")
assert len(rows) == 1200 and rows == make()
source = args.intent or data/"predictions/intent.jsonl"
intent = read(source)
known = {r["label"] for r in rows}
assert [r["id"] for r in intent] == [r["id"] for r in rows]
assert all(set(r) == {"id", "deployed", "arctic", "lower", "keyword", "svm"}
           and set(r.values()) - {r["id"]} <= known for r in intent)
write(args.out/"inputs.json", {"intent_source": "external" if args.intent else "recorded",
                               "intent_sha256": digest(source)})
print("Classifier input:", "external" if args.intent else "recorded", flush=True)
save_rows(args.out/"intent.jsonl", intent)
torch.set_num_threads(5)
base = args.cache/"mapper"
tokenizer = T5Tokenizer.from_pretrained(base, local_files_only=True)
changes = {}
for control in (False, True):
    model = AutoModelForSeq2SeqLM.from_pretrained(base, local_files_only=True).eval()
    if not control:
        apply_update(model, args.cache/"adapter/adapter.safetensors")
    prompts, unique = {}, {}
    for case, pred in zip(rows, intent, strict=True):
        if not case["endpoint"]:
            continue
        cues = {k: pred[k] for k in ("deployed", "arctic", "lower")}
        cues.update(expected=case["label"], absent="")
        if control:
            cues = {"unadapted": pred["deployed"]}
        calls = {k: f"{v} | - | {case['text']}" for k, v in cues.items()}
        prompts[case["id"]] = calls
        unique.update(dict.fromkeys(calls.values()))
    order = sorted(unique, key=len)
    name = "control" if control else "mapper"
    for start in range(0, len(order), 32):
        group = order[start:start+32]
        unique.update(zip(group, decode(model, tokenizer, group), strict=True))
        if start % 160 == 0:
            print(name, start + len(group), "of", len(order), "distinct inputs", flush=True)
    del model
    results = [dict(id=key, **{k: unique[prompt] for k, prompt in calls.items()})
               for key, calls in prompts.items()]
    assert len(results) == 900
    save_rows(args.out/f"{name}.jsonl", results)
    reference = read(data/f"predictions/{name}.jsonl")
    assert [r["id"] for r in reference] == list(prompts)
    for k in cues:
        changes[k] = [r["id"] for r, ref in zip(results, reference) if r[k] != ref[k]]
        print(k, "changed predictions:", len(changes[k]), flush=True)
write(args.out/"differences.json", changes)
subprocess.run([sys.executable, "-B", data/"score.py", "--predictions", args.out,
                "--out", args.out/"results"], check=True)
import csv
with (args.out/"results/mapping.csv").open(newline="") as stream:
    samples = [row for row in csv.DictReader(stream) if row["condition"] == "deployed"]
assert len(samples) == 900
def total(key):
    return sum(int(r[key]) for r in samples)

print(f"Fresh FLAN-T5: {total('endpoint')}/900 endpoints, {total('exact')}/900 exact, "
      f"{total('fields')}/{total('total_fields')} fields ({total('fields')/total('total_fields'):.2%}).")
