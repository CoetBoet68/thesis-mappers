"""Small CPU-only classifier. Its only output is a route or an abstention."""

import json
import re
from functools import lru_cache
from math import exp
from pathlib import Path

SEARCH = "/jira/issues:search"
COMMENTS = "/jira/issues/comments:list"
CREATE = "/jira/issues:create"
ADD = "/jira/issues/comments:add"
ALLOWED = {"jira_context": (SEARCH, COMMENTS), "jira_action": (CREATE, ADD)}
KEY = re.compile(r"(?<![\w-])[A-Z][A-Z0-9_]*-[1-9][0-9]*(?![\w-]|\.\d|/)", re.IGNORECASE | re.ASCII)
KINDS = re.compile(r"\b(task|bug|feature|story|stories)s?\b", re.IGNORECASE)
NOTE = re.compile(
    r"\b(comments?|notes?|discussion|thread|repl(?:y|ies)|feedback|response|conversation|"
    r"said|say|saying|written|remark(?:s)?|messages?|chatter|write back|let .{1,32} know)\b",
    re.IGNORECASE,
)
WRITE = re.compile(
    r"\b(add|open|create|file|raise|record|make|report|log|post|put|new|turn|enter|initiate|"
    r"write|leave|send|append|drop|set up|submit|start|need|like|register|track|lodge)\b",
    re.IGNORECASE,
)
QUOTE = re.compile(r""""([^"]*)"|“([^”]*)”|(?<!\w)'([^'\n]*)'(?!\w)|‘([^’]*)’""")
WEIGHTS = Path(__file__).with_name("jira_router_v1.json")


def features(intent: str, prompt: str) -> dict[str, int]:
    """Only structure enters the classifier. Never include a key, payload or user vocabulary."""
    text = QUOTE.sub(" LITERAL ", prompt)
    if intent == "jira_action" and ":" in text:
        verb, _, content = text.partition(":")
        text = verb + (": LITERAL" if content.strip() else ":")
    if intent == "jira_context":
        # A question about historical actions does not request another write.
        text = re.sub(
            r"\bdid (?:we|you|they|i|the team) (?:create|add|log|file|open|raise|submit|enter)\b",
            "previously",
            text,
            flags=re.IGNORECASE,
        )
    keys = KEY.findall(text)
    flags = {
        "write": intent == "jira_action",
        "key": bool(keys),
        "multiple_keys": len(keys) > 1,
        "type": bool(KINDS.search(text)),
        "issue_noun": intent == "jira_context"
        and bool(re.search(r"\b(?:issues?|tickets?|jira)\b", text, re.IGNORECASE)),
        "comment": bool(NOTE.search(text)),
        "new_or_write": bool(WRITE.search(text)),
        "literal": "LITERAL" in text,
        "colon": ":" in text,
        "empty_body": text.rstrip().endswith(":"),
        "date": bool(
            re.search(
                r"\b(today|yesterday|(?:last|this|past) (?:week|month|\d+ days)|\d{4}-\d\d-\d\d)\b",
                text,
                re.IGNORECASE,
            )
        ),
        "topic": bool(
            re.search(r"\b(about|matching|mention\w*|contain\w*|refer\w*)\b", text, re.IGNORECASE)
        ),
        "ordered": bool(
            re.search(r"\b(newest|oldest|latest|first|ascending|descending)\b", text, re.IGNORECASE)
        ),
        "read": bool(
            re.search(
                r"\b(list|get|read|fetch|find|search|show|view|look|display|what)\b",
                text,
                re.IGNORECASE,
            )
        ),
        "uncertain": bool(
            re.search(
                r"\b(cancel|scrap|or|not|maybe|instead|ignore|either|unsure)\b", text, re.IGNORECASE
            )
        ),
    }
    return {name: int(value) for name, value in flags.items()}


@lru_cache(maxsize=1)
def model():
    return json.loads(WEIGHTS.read_text(encoding="utf-8"))


def route(intent: str, prompt: str, weights: dict | None = None) -> str | None:
    if intent not in ALLOWED:
        return None
    data = model() if weights is None else weights
    x = features(intent, prompt)
    scores = {
        label: params["bias"] + sum(params["weights"][name] * value for name, value in x.items())
        for label, params in data["classes"].items()
    }
    label = max(scores, key=scores.get)
    confidence = 1 / sum(exp(v - scores[label]) for v in scores.values())
    if label in ALLOWED[intent] and confidence >= data["threshold"]:
        return label
    return None
