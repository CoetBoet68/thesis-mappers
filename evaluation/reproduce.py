"""Verify the stored study data and repeat the calculations from individual records."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
if not __debug__:
    sys.exit("Run without -O so the checks are active.")
if sys.version_info < (3, 12):
    sys.exit("Use Python 3.12 or newer.")


def lines(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return [json.loads(row) for row in f]


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run(name, *args, expected=None):
    cmd = [sys.executable, "-B", HERE / name, *args]
    print("Checking", name, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    for option in ("KAN43_EVIDENCE", "KAN43_RUN", "INTENT_RUN", "NOTES_RUN", "ANSWER_WORK", "PYTHONPATH"):
        env.pop(option, None)
    if expected is None:
        subprocess.run(cmd, check=True, env=env, cwd=HERE)
        return
    data = subprocess.check_output(cmd, env=env, cwd=HERE)
    reference = (HERE / expected).read_bytes()
    if expected.endswith(".json"):
        assert json.loads(data) == json.loads(reference), name
    else:
        assert data == reference, name


for row in (HERE / "SHA256SUMS").read_text().splitlines():
    digest, filename = row.split("  ", 1)
    target = HERE / filename
    assert target.resolve().is_relative_to(HERE) and not target.is_symlink()
    with target.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch: {filename}")
print("Checksums verified.", flush=True)

# Each row has one gold endpoint and a variable number of required arguments.
gold = {r["id"]: r["gold"] for r in lines("initial/holdout.jsonl")}
pred = {r["id"]: r["parsed"] for r in lines("initial/service.jsonl") if r["id"].startswith("holdout.")}
assert len(gold) == 864 and gold.keys() == pred.keys()
for row in table("initial/metrics.csv"):
    endpoint = row["group"]
    if row["method"] != "service" or not (endpoint.startswith("/") or endpoint == "all"):
        continue
    batch = [(ref, pred[k] or {}) for k, ref in gold.items() if endpoint in ("all", ref["endpoint"])]
    fields = [k in obj and obj[k] == v for ref, obj in batch for k, v in ref.items() if k != "endpoint"]
    counts = (len(batch), sum(ref["endpoint"] == obj.get("endpoint") for ref, obj in batch),
              sum(ref == obj for ref, obj in batch), sum(fields), len(fields))
    assert counts == tuple(int(row[k]) for k in ("n", "endpoint", "exact", "field_ok", "field_n"))
    print("Table 25:", endpoint, *counts)

run("holdout/test_score.py")
with TemporaryDirectory() as work:
    new = Path(work) / "results"
    run("holdout/score.py", "--out", new)
    run("holdout/diagnostics.py", "--out", new)
    for name in ("metrics.json", "mapping.csv", "errors.json", "argument_errors.csv"):
        assert (new / name).read_bytes() == (HERE / "holdout/results" / name).read_bytes(), name
run("power/power.py", expected="power/inputs/power.csv")
observations = [r for r in table("holdout/results/mapping.csv") if r["condition"] == "deployed"]
def count(column):
    return sum(int(row[column]) for row in observations)
assert len(observations) == 900 and count("endpoint") == 815 and count("exact") == 544
assert count("fields") == 993 and count("total_fields") == 1500
rate = count("fields") / count("total_fields")
print(f"Table 28: {len(observations)} requests, {count('endpoint')} endpoints, {count('exact')} exact.")
print(f"Field accuracy: {count('fields')}/{count('total_fields')} = {rate:.2%}.")
print(f"Original >75%: {rate > .75}. Revised >60%: {rate > .60}.")

print("All checks passed.")
