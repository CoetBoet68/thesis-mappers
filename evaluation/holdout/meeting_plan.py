"""Bind the ordered FLAN-T5 output to typed API arguments.

There is deliberately no command grammar here. The prompt can only corroborate
generated identifiers and verbatim fields. It cannot select an operation.
"""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import hashlib
import json
import re
from services.api_client import provider_scope, target_for, valid_repo

SEARCH = "/jira/issues:search"
COMMENTS = "/jira/issues/comments:list"
CREATE = "/jira/issues:create"
ADD = "/jira/issues/comments:add"
PULLS = "/github/pulls:list"
PULL = "/github/pulls:get"
POST = "/github/pulls/comments:create"
EVENTS = "/gcal/events:list"
BOOK = "/gcal/events:create"


class Missing(ValueError):
    """Information Qwen needs to ask for."""


def scope(chat):
    current = provider_scope.get()
    keys = [
        (k, v["id"], v["target"]["id"]) for k, v in sorted(current.accounts.items())
    ]
    return hashlib.sha256(
        json.dumps([chat, current.user_id, current.revision, keys]).encode()
    ).hexdigest()


def previous(chat, rows):
    if not rows or rows[-1].get("role") != "assistant":
        return {}
    context = (rows[-1].get("meta") or {}).get("context") or {}
    return context if context.get("scope") == scope(chat) else {}


def literal(text, value):
    """Only restore an exact source span. Never send a generated replacement."""
    if not value.strip() or len(value) > 2000:
        raise Missing("the exact text to use")
    matches = list(re.finditer(re.escape(value), text, re.I | re.ASCII))
    if len(matches) != 1:
        raise Missing("the original wording of the proposed change")
    match = matches[0]
    return text[match.start() : match.end()]


def comment_span(text, generated):
    # Only the model identifies the text. Verify the complete span and preserve
    # trailing punctuation that SentencePiece may have omitted.
    body = literal(text, generated)
    before, _, suffix = text.partition(body)
    suffix = suffix.strip()
    if suffix and not all(c in ".!?,:;'”\"" for c in suffix):
        raise Missing("the complete text of the comment")
    return before, body + suffix.rstrip("'”\"")


def identifier(text, value):
    if not isinstance(value, str) or not re.search(
        r"(?<![A-Za-z0-9_./-])" + re.escape(value) + r"(?![A-Za-z0-9_/-]|\.\w)",
        text,
        re.I | re.ASCII,
    ):
        raise Missing("a single unambiguous record identifier")
    return value


def repository(ref):
    pieces = ref.split("/")
    if len(pieces) > 2 or not valid_repo(pieces[-1]):
        raise Missing("repository in the selected GitHub account")
    obj = {"repo": pieces[-1]}
    if len(pieces) == 2:
        obj["owner"] = pieces[0]
    return obj


def number(text, n):
    if not re.fullmatch(r"[1-9][0-9]{0,14}", n) or not re.search(
        r"(?<!\d)" + n + r"(?!\d)", text
    ):
        raise Missing("pull request number")
    return int(n)


def calendar(mode, args, text):
    zone = ZoneInfo(target_for("calendar")["timezone"])
    now = datetime.now(timezone.utc).astimezone(zone)
    start = now
    end = None
    limit = 8
    if mode == "next" and len(args) == 1:
        limit = int(args[0])
        if not 1 <= limit <= 25:
            raise Missing("a number of events from 1 to 25")
    elif mode == "days" and len(args) == 1:
        n = int(args[0])
        if not 1 <= n <= 90:
            raise Missing("a period of up to 90 days")
        end = start + timedelta(days=n)
    elif mode == "day" and len(args) == 1 or mode == "book" and len(args) == 3:
        day = args[0] if mode == "day" else args[1]
        if day not in ("today", "tomorrow"):
            raise Missing("the day of the meeting")
        start = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            days=int(day == "tomorrow")
        )
        if mode == "book":
            title, day, time = args
            literal(text, day)
            literal(text, time)
            h, m = map(int, time.split(":"))
            start = start.replace(hour=h, minute=m)
            if start <= now or start.astimezone(timezone.utc).astimezone(zone) != start:
                raise Missing(
                    "a valid future start time in the selected calendar time zone"
                )
            return dict(
                endpoint=BOOK,
                summary=literal(text, title),
                start=start.isoformat(),
                end=(start + timedelta(minutes=30)).isoformat(),
            )
        end = start + timedelta(days=1)
    elif mode != "events" or args:
        raise Missing("the date and start time for this event")
    return dict(
        endpoint=EVENTS,
        timeMin=start.isoformat(),
        maxResults=limit,
        singleEvents=True,
        orderBy="startTime",
        **({"timeMax": end.isoformat()} if end else {}),
    )


def bind(prediction, intent, text, history):
    """Return a list of typed reads, a single proposed write, or a dialogue operation."""
    if not isinstance(prediction, dict):
        raise Missing("what information or action you need")
    op = prediction.get("operation")
    args = prediction.get("arguments")
    if (
        not isinstance(op, str)
        or not isinstance(args, list)
        or not all(isinstance(s, str) and s.strip() for s in args)
    ):
        raise Missing("the request or record to work with")
    # Two independent predictions must agree before a new write is offered.
    writes = {
        "post": "github_action",
        "draft": "github_action",
        "jira comment": "jira_action",
        "create": "jira_action",
        "book": "calendar_action",
    }
    if op in writes and intent != writes[op]:
        raise Missing("whether to view the record or propose a change")
    if op in {"chat", "notes", "clarify", "missing time"} and not args:
        return op, []
    if op == "complete" and len(args) == 1 and history.get("kind") == "draft":
        prior = history["proposal"]
        if prior.get("endpoint") != POST or set(prior) - {
            "endpoint",
            "repo",
            "owner",
            "body",
        }:
            raise Missing("the original pull request and comment")
        return op, [{**prior, "pull_number": number(text, args[0])}]
    if op in {"repeat", "select", "group", "comments on selection"} and re.search(
        r"(?<!\w)(?:[A-Z][A-Z0-9_]*-|#)[1-9][0-9]*\b", text, re.ASCII | re.I
    ):
        raise Missing(
            "the specific identifier to open instead of the previous selection"
        )
    if op in ("post", "draft") and len(args) in (2, 3):
        prefix, msg = comment_span(text, args[-1])
        ref = identifier(prefix, args[0])
        fields = dict(endpoint=POST, **repository(ref), body=msg)
        if op == "draft" or len(args) == 2:
            return "draft", [fields]
        return op, [dict(**fields, pull_number=number(prefix, args[1]))]
    if op == "pull" and len(args) == 2:
        return op, [
            dict(
                endpoint=PULL,
                **repository(identifier(text, args[0])),
                pull_number=number(text, args[1]),
            )
        ]
    if op == "pulls" and len(args) <= 1:
        repo = repository(identifier(text, args[0])) if args else {}
        return op, [dict(endpoint=PULLS, **repo, state="open", per_page=8)]
    pull_scope = {
        "assigned pulls": "assigned",
        "reviews": "requested",
        "required": "required",
        "authored": "authored",
        "recent pulls": "recent_authored",
    }
    if op in pull_scope and not args:
        return op, [
            dict(
                endpoint=PULLS,
                state="all" if op == "recent pulls" else "open",
                pull_filter=pull_scope[op],
                per_page=8,
            )
        ]
    if op == "create" and len(args) == 1:
        return op, [
            dict(endpoint=CREATE, issuetype="Task", summary=literal(text, args[0]))
        ]
    if op in ("issue", "comments", "jira comment"):
        keys = set(
            re.findall(r"(?<!\w)[A-Z][A-Z0-9_]*-[1-9][0-9]*\b", text.upper(), re.ASCII)
        )
        if len(args) != (2 if op == "jira comment" else 1) or keys != {args[0].upper()}:
            raise Missing("one Jira issue key")
        key = identifier(text, args[0]).upper()
        if op == "jira comment":
            return op, [
                dict(endpoint=ADD, issue_id=key, body=comment_span(text, args[1])[1])
            ]
        return op, [dict(endpoint=SEARCH if op == "issue" else COMMENTS, issue_id=key)]
    if op == "search" and len(args) == 1:
        return op, [dict(endpoint=SEARCH, text=literal(text, args[0]), maxResults=8)]
    if op == "assigned" and not args:
        return op, [dict(endpoint=SEARCH, assigned_to_me=True, maxResults=25)]
    if op == "remaining" and not args:
        return op, [
            dict(endpoint=SEARCH, work_view=v, maxResults=25)
            for v in ("outstanding", "unassigned_created")
        ]
    if op in ("activity", "jira recent") and not args:
        calls = [dict(endpoint=SEARCH, work_view="recent", maxResults=8)]
        if op == "activity":
            calls.append(
                dict(
                    endpoint=PULLS,
                    state="all",
                    pull_filter="recent_authored",
                    per_page=8,
                )
            )
        return op, calls
    if op == "tasks" and not args:
        return op, [dict(endpoint=SEARCH, issue_types=["Task"], maxResults=8)]
    if op == "issues" and not args:
        return op, [dict(endpoint=SEARCH, maxResults=8)]
    if op == "brief" and not args:
        calls = [
            dict(endpoint=SEARCH, maxResults=5),
            dict(endpoint=PULLS, state="open", per_page=5),
        ]
        if "calendar" in provider_scope.get().accounts:
            calls.append(calendar("days", ["7"], text))
        return op, calls
    if op in ("events", "next", "days", "day", "book"):
        return op, [calendar(op, args, text)]
    if op in ("select", "group", "comments on selection", "repeat"):
        ids = history.get("ids", [])
        kind = history.get("kind")
        if not ids:
            raise Missing("which record from this chat you mean")
        if op == "group" and not args and history.get("counts"):
            return op, []
        if op == "select" and len(args) == 1:
            pos = {
                "first": 0,
                "second": 1,
                "third": 2,
                "fourth": 3,
                "fifth": 4,
                "last": -1,
            }.get(args[0])
            if pos is None or pos >= len(ids):
                raise Missing("an item on the displayed page")
        elif op in ("repeat", "comments on selection") and len(ids) == 1 and not args:
            pos = 0
        else:
            raise Missing("one item from the last page")
        if kind in ("issues", "issue"):
            return op, [
                dict(
                    endpoint=COMMENTS if op == "comments on selection" else SEARCH,
                    issue_id=ids[pos],
                )
            ]
        if kind in ("pulls", "pull") and op != "comments on selection":
            repo, n = ids[pos].rsplit("#", 1)
            return op, [dict(endpoint=PULL, repo=repo, pull_number=int(n))]
    raise Missing("the intended record and action")
