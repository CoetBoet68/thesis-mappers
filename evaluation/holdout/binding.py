"""Use project parsing and binding, supplying only the selected account's time zone."""

from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import sys
import types
from unittest.mock import patch
import re
from cases import HERE, TASKS

ROOT = HERE.parents[2]
from parse_operation import parse


class Frozen(datetime):
    @classmethod
    def now(cls, tz=None):
        d = cls(2027, 1, 13, 9, 0, tzinfo=timezone.utc)
        return d.astimezone(tz) if tz else d.replace(tzinfo=None)


def binder():
    api = types.ModuleType("services.api_client")
    api.provider_scope = None
    api.target_for = lambda name: {"timezone": "UTC"}
    api.valid_repo = lambda s: (
        isinstance(s, str)
        and s not in (".", "..")
        and bool(re.fullmatch(r"[A-Za-z0-9._-]{1,100}", s))
    )
    with patch.dict(sys.modules, {"services.api_client": api}):
        spec = spec_from_file_location(
            "test_plan", HERE / "meeting_plan.py"
        )
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    module.datetime = Frozen
    return module


BINDER = binder()
ENDPOINTS = {k: v[1] for k, v in TASKS.items() if v[1]}
ENDPOINTS.update({k: BINDER.EVENTS for k in ("days", "next", "day")})
ENDPOINTS.update(
    {k: BINDER.SEARCH for k in ("search", "assigned", "tasks", "issues", "jira recent")}
)
ENDPOINTS.update(
    {
        k: BINDER.PULLS
        for k in ("assigned pulls", "reviews", "required", "authored", "recent pulls")
    }
)


def request(plan, intent, text):
    if not plan:
        return None
    try:
        mode, calls = BINDER.bind(plan, intent, text, {})
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    if mode == "draft" or len(calls) != 1:
        return None
    return calls[0]


def assess(row, label, raw):
    prediction = parse(raw)
    op, *args = row["plan"]
    gold = {"operation": op, "arguments": args}
    target = request(gold, row["label"], row["text"])
    assert target and target["endpoint"] == row["endpoint"], row["id"]
    count = 0
    selected = None
    if prediction:
        name = prediction["operation"]
        selected = ENDPOINTS.get(name)
        if name == op:
            count = sum(a == b for a, b in zip(args, prediction["arguments"]))
    actual = request(prediction, label, row["text"])
    return dict(
        valid=int(prediction is not None),
        endpoint=int(selected == row["endpoint"]),
        exact=int(prediction == gold),
        fields=count,
        total_fields=len(args),
        bound_endpoint=int(bool(actual and actual.get("endpoint") == row["endpoint"])),
        bound_json=int(actual == target),
    )
