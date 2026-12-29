"""Build the frozen English prompt panel from a typed list of wording families."""

import collections
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
TASKS = {
    "issue": ("jira_context", "/jira/issues:search", "key"),
    "comments": ("jira_context", "/jira/issues/comments:list", "key"),
    "create": ("jira_action", "/jira/issues:create", "title"),
    "jira comment": ("jira_action", "/jira/issues/comments:add", "key body"),
    "pulls": ("github_context", "/github/pulls:list", "repo"),
    "pull": ("github_context", "/github/pulls:get", "repo num"),
    "post": ("github_action", "/github/pulls/comments:create", "repo num body"),
    "events": ("calendar_context", "/gcal/events:list", "count"),
    "book": ("calendar_action", "/gcal/events:create", "topic day clock"),
    "draft": ("github_action", None, None),
    "availability": ("calendar_context", None, None),
    "unscheduled": ("calendar_action", None, None),
}
SEED = 5902
KEYS = "OPS LND RPT LOG MKT UAT BLD AUD CLI MAP NAV DOC PAY HLP TST ARC URL IDX INT ENG".split()
REPOS = "plum kiln hatch compass beacon mint packet canvas orchard pigeon purple cable slate willow ripple fern mortar maple sand mirror spanner peach ferry wire vault meadow branch scout puzzle solar ladder cedar signal coast willow-api tally-worker lime-ui lint-kit reed-store crop-box desk-tools note-hub elm-cache sky-post log-trace blue-chip read-panel lime-docs leaf-search".split()
VERBS = [
    "Fix",
    "Review",
    "Document",
    "Retest",
    "Track",
    "Verify",
    "Automate",
    "Restore",
    "Improve",
    "Revise",
    "Check",
    "Replace",
]
SUBJECTS = [
    "report filters",
    "desktop uploads",
    "the email preview",
    "checkout notices",
    "archive access",
    "form hints",
    "audit exports",
    "menu labels",
    "the tag list",
    "image imports",
    "the print layout",
    "credit checks",
    "policy reminders",
    "time zone handling",
    "the error log",
    "draft retention",
    "release notes",
    "service alerts",
    "the help menu",
    "queued payments",
    "proxy headers",
    "phone sign in",
    "profile pictures",
    "the invoice total",
]
BODIES = [
    "we can go ahead after lunch",
    "the change is ready for another look",
    "this still breaks when the tab closes",
    "the fix works on the test server",
    "let us try the older build",
    "I can take this one",
    "we need one more approval",
    "the new layout is much clearer",
    "the sample does not load",
    "please double check the dates",
    "the tests passed on my laptop",
    "this can wait until next week",
    "please keep the old values",
    "I need a second opinion",
    "the draft looks fine",
    "the copy needs another edit",
    "I will update the notes",
    "we agreed to remove the flag",
    "the review can start now",
    "can we add a test for this?",
    "we need to check this again.",
    "please do not close this yet.",
    "the import ran twice!",
    "that is the expected output.",
]
TOPICS = [
    "Forecast",
    "Website",
    "Incident",
    "Design",
    "Process",
    "Vendor",
    "Launch",
    "Hiring",
    "Testing",
    "Delivery",
    "Customer",
    "Audit",
    "Billing",
    "Migration",
    "Support",
    "Pilot",
    "Service",
    "Budget",
    "Ledger",
    "Product",
    "Campaign",
    "Marketing",
    "Operations",
    "Integration",
    "Retention",
]
EVENTS = [
    "check",
    "review",
    "planning",
    "briefing",
    "handover",
    "discussion",
    "workshop",
    "update",
    "demo",
    "retrospective",
    "sync",
]


def families():
    sections = collections.defaultdict(list)
    for line in (HERE / "phrases.txt").read_text().splitlines():
        if line.startswith("["):
            k = line[1:-1]
            assert k in TASKS
        elif line:
            sections[k].append(line)
    assert set(TASKS) == set(sections)
    assert all(len(q) == 25 for q in sections.values())
    return sections


def make():
    rng = random.Random(SEED)
    values = {
        "key": [f"{k}-{n}" for k in KEYS for n in range(101, 301)],
        "repo": REPOS,
        "num": [str(n) for n in range(1, 501)],
        "title": [f"{v} {s}" for v in VERBS for s in SUBJECTS],
        "body": BODIES,
        "topic": [f"{t} {e}" for t in TOPICS for e in EVENTS],
        "clock": [f"{h:02d}:{m:02d}" for h in range(8, 19) for m in (0, 15, 30, 45)],
        "count": [str(n) for n in range(2, 15)],
    }
    out = []
    for j, (k, templates) in enumerate(families().items()):
        label, endpoint, arg_order = TASKS[k]
        for i, tmpl in enumerate(templates):
            variants = {a: rng.sample(v, 4) for a, v in values.items()}
            family = f"{j + 1:02d}-{i + 1:02d}"
            for z in range(4):
                fields = {a: values[z] for a, values in variants.items()}
                fields["day"] = "tomorrow"
                op = k
                if k == "events":
                    op = "days" if "days" in tmpl else "next"
                gold = (
                    [op] + [fields[a] for a in arg_order.split()] if endpoint else None
                )
                row = dict(
                    id=f"{family}-{z + 1}",
                    family=family,
                    task=k,
                    text=tmpl.format(**fields),
                    label=label,
                    endpoint=endpoint,
                    plan=gold,
                )
                out.append(row)
    assert len(out) == len({r["text"].casefold() for r in out}) == 1200
    assert set(collections.Counter(r["label"] for r in out).values()) == {200}
    counts = collections.Counter(r["endpoint"] for r in out if r["endpoint"])
    assert len(counts) == 9 and set(counts.values()) == {100}
    return out


if __name__ == "__main__":
    rows = make()
    with (HERE / "holdout.jsonl").open("x") as out:
        for r in rows:
            out.write(json.dumps(r, sort_keys=True) + "\n")
