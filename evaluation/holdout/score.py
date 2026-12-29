"""Reproduce the grouped estimates and paired tests from saved raw predictions."""

import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from binding import assess, BINDER
from cases import HERE, make

# A generated briefing may inspect the list of connected providers.
# Supply only their names. Multi-call outputs still fail a single-call test.
BINDER.provider_scope = SimpleNamespace(
    get=lambda: SimpleNamespace(accounts=("jira", "github", "calendar"))
)

REPS = 10000
SEED = 5902
KEYS = ["keyword", "svm", "deployed", "arctic", "lower"]
MAPS = ["deployed", "arctic", "lower", "expected", "absent"]
METRICS = [
    "valid",
    "endpoint",
    "exact",
    "fields",
    "total_fields",
    "bound_endpoint",
    "bound_json",
]
LIMITS = {"macro_f1": 0.9, "endpoint": 0.9, "exact": 0.5, "fields": 0.75}


def read(file):
    return [json.loads(v) for v in file.read_text().splitlines()]


def macro(x):
    return (
        2 * np.diagonal(x, axis1=-1, axis2=-2) / np.maximum(x.sum(-1) + x.sum(-2), 1)
    ).mean(-1)


def weights(rows, stratum, rng):
    assert len(rows) % 4 == 0
    assert all(
        len({x["family"] for x in rows[i : i + 4]}) == 1 for i in range(0, len(rows), 4)
    )
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows[::4]):
        groups[r[stratum]].append(i)
    a = np.zeros((REPS, len(rows) // 4), dtype="float64")
    for indices in groups.values():
        n = len(indices)
        a[:, indices] = rng.multinomial(n, [1 / n] * n, size=REPS)
    return a


def summary(point, b, threshold=None):
    a, z = np.quantile(b, [0.025, 0.975])
    out = dict(estimate=float(point), lower=float(a), upper=float(z))
    if threshold is not None:
        out.update(
            threshold=threshold,
            point_pass=bool(point > threshold),
            lower_above=bool(a > threshold),
        )
    return out


def matrix(rows, intent, k, classes):
    pairs = [
        (classes.index(r["label"]), classes.index(intent[r["id"]][k])) for r in rows
    ]
    z = np.zeros((len(pairs), 6, 6))
    for j, (g, p) in enumerate(pairs):
        z[j, g, p] = 1
    return z.reshape(-1, 4, 6, 6).sum(1)


def classify(rows, intent, rng, classes, out):
    draws = weights(rows, "label", rng)
    arrays = {}
    for k in KEYS:
        x = matrix(rows, intent, k, classes)
        observed = x.sum(0)
        boots = (draws @ x.reshape(len(x), 36)).reshape(-1, 6, 6)
        act = [i for i, t in enumerate(classes) if t.endswith("action")]
        read = [i for i, t in enumerate(classes) if t.endswith("context")]
        estimates = summary(macro(observed), macro(boots), LIMITS["macro_f1"])
        out[k] = dict(
            correct=int(observed.trace()),
            total=len(rows),
            macro_f1=estimates,
            read_as_action=int(observed[read][:, act].sum()),
            action_as_read=int(observed[act][:, read].sum()),
            confusion=observed.astype("int").tolist(),
        )
        arrays[k] = x
    return arrays, draws


def rates(x):
    return {
        k: x[..., i] / x[..., 4] if k == "fields" else x[..., i]
        for i, k in enumerate(METRICS)
        if k != "total_fields"
    }


def mapping(rows, intent, guess, rng, details, out):
    draws = weights(rows, "endpoint", rng)
    arrays = {}
    for k in guess[rows[0]["id"]]:
        vectors = []
        counts = collections.defaultdict(collections.Counter)
        for r in rows:
            key = r["id"]
            if k == "expected":
                label = r["label"]
            elif k in ("unadapted", "absent"):
                label = intent[key]["deployed"]
            else:
                label = intent[key][k]
            fields = assess(r, label, guess[key][k])
            vectors.append([fields[c] for c in METRICS])
            fields["n"] = 1
            counts[r["endpoint"]].update(fields)
            details.append(dict(id=key, condition=k, **fields))
        x = np.array(vectors, dtype="float64").reshape(-1, 4, len(METRICS)).sum(1)
        totals = x.sum(0)
        reps = rates(draws @ x)
        point = rates(totals)
        measures = {}
        for i, m in enumerate(METRICS):
            if m == "total_fields":
                continue
            n = len(rows)
            denom = n if m != "fields" else int(totals[4])
            factor = n if m != "fields" else 1
            measures[m] = dict(
                correct=int(totals[i]),
                n=denom,
                **summary(point[m] / factor, reps[m] / factor, LIMITS.get(m)),
            )
        out[k] = dict(metrics=measures, endpoints=dict(counts))
        arrays[k] = x[:, 2]
    return arrays, draws


def paired(a, b, weights, metric, rng):
    if metric == "macro_f1":

        def f(d):
            counts = (d @ a.reshape(len(a), 36)).reshape(-1, 6, 6)
            others = (d @ b.reshape(len(b), 36)).reshape(-1, 6, 6)
            return macro(counts) - macro(others)

        obs = macro(a.sum(0)) - macro(b.sum(0))
        draws = f(weights)
        diff = (a - b).reshape(len(a), 36)
        swap = rng.integers(0, 2, size=weights.shape) @ diff
        swap = swap.reshape(-1, 6, 6)
        perm = macro(a.sum(0) - swap) - macro(b.sum(0) + swap)
    else:
        d = (a - b) / 4
        obs = d.mean()
        draws = (weights @ d) / len(a)
        perm = ((rng.integers(0, 2, size=weights.shape) * 2 - 1) @ d) / len(a)
    p = float((1 + np.sum(abs(perm) >= abs(obs) - 1e-12)) / (REPS + 1))
    return dict(metric=metric, p=p, **summary(obs, draws))


def holm(values):
    high = 0.0
    for j, item in enumerate(sorted(values, key=lambda v: v["p"])):
        high = max(high, min(1.0, item["p"] * (len(values) - j)))
        item["holm_p"] = high


def score(path, control=True):
    rows = read(HERE / "holdout.jsonl")
    assert rows == make()
    maps = [r for r in rows if r["endpoint"]]
    classes = sorted({r["label"] for r in rows})

    def records(name, expected):
        a = read(path / (name + ".jsonl"))
        assert [x["id"] for x in a] == [x["id"] for x in expected]
        return {x["id"]: {k: v for k, v in x.items() if k != "id"} for x in a}

    intent = records("intent", rows)
    raw = records("mapper", maps)
    assert all(set(r) == set(MAPS) for r in raw.values())
    if control:
        for key, r in records("control", maps).items():
            assert set(r) == {"unadapted"}
            raw[key].update(r)
    rng = np.random.default_rng(SEED)
    preferred = json.loads((HERE / "comparison.json").read_text())["best_on_validation"]
    out = dict(
        classes=classes, intent={}, mapping={}, contrasts={}, seed=SEED, replicates=REPS
    )
    effects = out["contrasts"]
    arrays, draw = classify(rows, intent, rng, classes, out["intent"])
    details = []
    scores, boots = mapping(maps, intent, raw, rng, details, out["mapping"])
    for k in ("svm", preferred):
        effects["deployed_minus_" + k] = paired(
            arrays["deployed"], arrays[k], draw, "macro_f1", rng
        )
    for k in ("absent", "expected"):
        effects["deployed_minus_" + k] = paired(
            scores["deployed"], scores[k], boots, "exact", rng
        )
    holm(list(effects.values()))
    close = {
        key.rsplit("-", 1)[0]
        for key, v, _ in json.loads((HERE / "overlap.json").read_text())["nearest"]
        if v >= 0.8
    }
    retained = [i for i, r in enumerate(rows[::4]) if r["family"] not in close]
    kept = [i for i, r in enumerate(maps[::4]) if r["family"] not in close]
    out["sensitivity"] = dict(
        removed=sorted(close),
        n=len(retained) * 4,
        deployed_f1=float(macro(arrays["deployed"][retained].sum(0))),
        mapping_n=len(kept) * 4,
        deployed_exact=int(scores["deployed"][kept].sum()),
    )
    return out, details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=HERE / "predictions")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-control", action="store_true")
    args = p.parse_args()
    result, details = score(args.predictions, not args.skip_control)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "metrics.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    with (args.out / "mapping.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    for key, r in result["intent"].items():
        print(
            key, r["correct"], round(r["macro_f1"]["estimate"], 4), r["read_as_action"]
        )
    for key, r in result["mapping"].items():
        print(key, {k: v["correct"] for k, v in r["metrics"].items()})
