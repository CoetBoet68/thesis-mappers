"""Describe the errors after scoring, with no change to the original labels or scores."""

import argparse
import collections
import csv
import json
from pathlib import Path
import re
from score import read
from binding import assess, parse, request, ENDPOINTS
from cases import HERE, TASKS


def reduced(s):
    # This classification does not authorise correcting the value or granting credit.
    return " ".join(s.casefold().split()).rstrip(" .!?,:;")


def field_reason(gold, actual, key):
    if actual is None:
        return "missing"
    if gold == actual:
        return "correct"
    if gold.casefold() == actual.casefold():
        return "case"
    if reduced(gold) == reduced(actual):
        return "spacing_or_punctuation"
    if key == "num" and re.fullmatch("[0-9]+", actual):
        return "number_changed"
    if key == "count" and re.fullmatch("[0-9]+", actual):
        return "count_changed"
    if key == "key" and re.fullmatch("[a-zA-Z]+-[0-9]+", actual):
        return "key_changed"
    if key == "clock" and re.fullmatch("[0-9]+:[0-9]+", actual):
        return "time_changed"
    return "substituted"


def diagnose(row, raw, intent):
    expected = row["plan"]
    gold = dict(operation=expected[0], arguments=expected[1:])
    plan = parse(raw)
    if not plan:
        problem = "invalid_array"
    elif gold["operation"] != plan["operation"]:
        other = ENDPOINTS.get(plan["operation"])
        if other is None:
            problem = "no_single_endpoint"
        elif other == row["endpoint"]:
            problem = "same_endpoint_other_operation"
        else:
            problem = "other_endpoint"
    else:
        problem = ""
    fields = TASKS[row["task"]][2].split()
    wrong = collections.Counter()
    result = []
    for i, (k, v) in enumerate(zip(fields, gold["arguments"], strict=True)):
        predicted = (
            plan["arguments"][i] if plan and len(plan["arguments"]) > i else None
        )
        kind = problem or field_reason(v, predicted, k)
        if kind != "correct":
            wrong[kind] += 1
        result.append((k, kind))
    if problem:
        reason = problem
    elif plan == gold:
        reason = "correct"
    elif "missing" in wrong:
        reason = "missing_argument"
    elif len(plan["arguments"]) > len(fields):
        reason = "extra_argument"
    elif all(k in ("case", "spacing_or_punctuation") for k in wrong):
        reason = "surface_difference"
    else:
        reason = "substituted_argument"
    expected_request = request(gold, row["label"], row["text"])
    bound = request(plan, intent, row["text"])
    if not bound:
        end = "no_single_request"
    elif expected_request == bound:
        end = "correct"
    elif expected_request["endpoint"] == bound["endpoint"]:
        end = "wrong_arguments"
    else:
        end = "wrong_endpoint"
    measured = assess(row, intent, raw)
    assert measured["fields"] == len(fields) - sum(wrong.values())
    assert measured["exact"] == int(reason == "correct")
    assert measured["bound_json"] == int(end == "correct")
    unexpected_write = (
        row["label"].endswith("context")
        and bound
        and bound["endpoint"].endswith((":create", ":add"))
    )
    return reason, result, end, bool(unexpected_write)


def main(path, out):
    inputs = read(HERE / "holdout.jsonl")
    labels = {r["id"]: r["deployed"] for r in read(path / "intent.jsonl")}
    outputs = {r["id"]: r["deployed"] for r in read(path / "mapper.jsonl")}
    counters = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    table = []
    for row in inputs:
        if not row["endpoint"]:
            continue
        key = row["id"]
        raw = outputs[key]
        problem, field_scores, state, unexpected = diagnose(row, raw, labels[key])
        for name in ("total", row["endpoint"]):
            group = counters[name]
            group["raw"][problem] += 1
            group["bound"][state] += 1
            group["transition"][problem + " -> " + state] += 1
            if unexpected:
                group["unexpected_write"]["proposals"] += 1
            for field, category in field_scores:
                group["arguments"][category] += 1
                group["argument_" + field][category] += 1
            if row["task"] in ("pull", "post"):
                number = row["plan"][2]
                correct = next(v == "correct" for k, v in field_scores if k == "num")
                group["digits_" + str(len(number))][
                    "correct" if correct else "incorrect"
                ] += 1
        for field, category in field_scores:
            table.append(
                dict(
                    id=key,
                    endpoint=row["endpoint"],
                    plan=problem,
                    binding=state,
                    argument=field,
                    verdict=category,
                )
            )
    assert len(table) == 1500
    out.mkdir(exist_ok=True, parents=True)
    with (out / "argument_errors.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    with (out / "errors.json").open("x") as f:
        json.dump(counters, f, sort_keys=True, indent=2)
        f.write("\n")
    print(
        dict(counters["total"]["raw"]),
        dict(counters["total"]["arguments"]),
        dict(counters["total"]["bound"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=HERE / "predictions")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.predictions, args.out)
