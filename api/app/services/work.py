"""An optional classifier for conversational requests which span multiple endpoints.

A classification is a hint, never a provider identity, resource ID or write permission.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path


def features(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])} | {
        "/" + token[i:i+4] for word in words for token in ("^"+word+"$",)
        for i in range(len(token)-3)
    }


@lru_cache(maxsize=1)
def model():
    return json.loads(Path(__file__).with_name("work.json").read_text())


def predict(text):
    data = model()
    keys = sorted(features(text) & data["weights"].keys())
    if not keys:
        return None
    scale = math.sqrt(len(keys))
    scores = sorted(((offset + sum(data["weights"][k][i] for k in keys)/scale, label)
                     for i, (label, offset) in enumerate(zip(data["labels"], data["bias"]))), reverse=True)
    (score, label), (other, _) = scores[:2]
    if label == "default" or score < 0 or score - other < .45:
        return None
    return {"operation": label, "margin": round(score - other, 3)}


def personal_plan(intent, prompt):
    # The model can suggest only personal reads. Explicit subjects, predicates,
    # ids and change requests belong to the endpoint-specific mapper.
    text = prompt.casefold()
    if not re.search(r"\b(?:i|me|my|mine|myself)\b", text):
        return None
    if re.search(r"[/#@:<>]|\b[\w]+-\d+|\b(?:for|by|to)\s+(?!me\b|my\b|do\b|finish\b|complete\b|work\b|review\b)\w+"
                 r"|\b(?:schedule|book|create|add|comment|update|edit|remove|delete|close|assign|send|post|"
                 r"tomorrow|today|yesterday|sprint|before|after|due|overdue|week|month|priority|"
                 r"team|we|our|their|calendar|events?|meetings?|others?|review)\b", text):
        return None
    plan = predict(text)
    if not plan:
        return None
    if intent.startswith("calendar") and not re.search(r"\b(work|tasks?|issues?|tickets?|progress)\b", text):
        return None
    github = bool(re.search(r"\b(?:github|prs?|pull requests?)\b", text))
    jira = bool(re.search(r"\b(?:jira|tasks?|issues?|tickets?)\b", text))
    if github and (jira or plan["operation"] == "remaining_work"):
        return None
    if plan["operation"] == "recent_work":
        sources = ["github"] if github else ["jira"] if jira else ["jira", "github"]
    else:
        sources = ["jira"]
    return {"endpoint": "personal_work", "sources": sources, **plan}
