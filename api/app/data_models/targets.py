"""Training contract for the mapper. Resource scope comes from the signed-in connection."""

from datetime import datetime
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def clean(text: str) -> str:
    if "\x00" in text:
        raise ValueError("Text cannot contain a NUL character.")
    return text


def nonempty(text: str) -> str:
    if not clean(text).strip():
        raise ValueError("Text cannot be blank.")
    return text


def repository(text: str) -> str:
    if text in {".", ".."} or not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", text):
        raise ValueError("Invalid repository name.")
    return text


Text = Annotated[str, Field(max_length=16000), AfterValidator(nonempty)]
SearchText = Annotated[str, Field(max_length=16000), AfterValidator(clean)]
Repo = Annotated[str, AfterValidator(repository)]
Issue = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*-[1-9][0-9]*$", max_length=128)]
Kind = Literal["task", "issue", "bug", "story", "epic", "feature"]


def check_bounds(lower: str | None, upper: str | None, *, date_only=False) -> None:
    def parse(value):
        if value is None:
            return None
        if (
            len(value) > 40
            or not re.fullmatch(
                r"\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?(?:Z|[+-]\d\d:\d\d)?)?",
                value,
            )
            or (len(value) == 10 and not date_only)
        ):
            raise ValueError("Expected an ISO date and time.")
        stamp = datetime.fromisoformat(value)
        if date_only and stamp.date() == datetime.max.date():
            raise ValueError("An exclusive day boundary must be representable.")
        return stamp

    a, b = parse(lower), parse(upper)
    if a is not None and b is not None:
        if bool(a.tzinfo) != bool(b.tzinfo):
            raise ValueError("Date bounds must use consistent time zones.")
        if a > b or (a == b and not date_only):
            raise ValueError("Invalid time interval.")


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Search(Fields):
    text: SearchText | None = None
    issue_id: Issue | None = None
    assigned_to_me: bool = False
    issue_types: list[Kind | Literal["all"]] | None = None
    created_from: str | None = None
    created_to: str | None = None

    @model_validator(mode="after")
    def filters(self):
        check_bounds(self.created_from, self.created_to, date_only=True)
        if self.issue_id and (
            self.assigned_to_me
            or self.issue_types
            or self.text
            or self.created_from
            or self.created_to
        ):
            raise ValueError(
                "Exact issue lookup cannot be combined with search filters."
            )
        return self


class Comments(Fields):
    issue_id: Issue
    orderBy: Literal["created ASC", "created DESC"] | None = None


class IssueCreate(Fields):
    issuetype: Kind
    summary: Annotated[Text, Field(max_length=255)]


class IssueComment(Fields):
    issue_id: Issue
    body: Text


class PullList(Fields):
    repo: Repo | None = None
    state: Literal["open", "closed", "all"] = "open"
    pull_filter: (
        Literal["required", "requested", "unreviewed", "authored", "assigned"] | None
    ) = None

    @model_validator(mode="after")
    def filters(self):
        if self.pull_filter and self.state != "open":
            raise ValueError("Personal and review filters require open pull requests.")
        return self


class Pull(Fields):
    repo: Repo
    pull_number: int = Field(gt=0)


class PullComment(Pull):
    body: Text


class Events(Fields):
    timeMin: str | None = None
    timeMax: str | None = None
    q: SearchText | None = None
    orderBy: Literal["startTime", "updated"] | None = None

    @model_validator(mode="after")
    def interval(self):
        check_bounds(self.timeMin, self.timeMax)
        return self


class Event(Fields):
    summary: Text
    start: str
    end: str

    @model_validator(mode="after")
    def interval(self):
        check_bounds(self.start, self.end)
        return self


CONTRACTS = {
    "/jira/issues:search": ("jira_context", Search),
    "/jira/issues/comments:list": ("jira_context", Comments),
    "/jira/issues:create": ("jira_action", IssueCreate),
    "/jira/issues/comments:add": ("jira_action", IssueComment),
    "/github/pulls:list": ("github_context", PullList),
    "/github/pulls:get": ("github_context", Pull),
    "/github/pulls/comments:create": ("github_action", PullComment),
    "/gcal/events:list": ("calendar_context", Events),
    "/gcal/events:create": ("calendar_action", Event),
}


# Owner corrections for meeting-v1 retain the exact arguments produced by FLAN.
# They are stored for review only. No correction is ever dispatched to a provider.
OPERATIONS = {
    "jira_context": {
        "issues": 0,
        "tasks": 0,
        "remaining": 0,
        "activity": 0,
        "assigned": 0,
        "jira recent": 0,
        "search": 1,
        "issue": 1,
        "comments": 1,
        "comments on selection": 0,
    },
    "jira_action": {"create": 1, "jira comment": 2},
    "github_context": {
        "pull": 2,
        "pulls": (0, 1),
        "authored": 0,
        "assigned pulls": 0,
        "reviews": 0,
        "required": 0,
        "recent pulls": 0,
    },
    "github_action": {"post": 3, "draft": 2},
    "calendar_context": {"events": 0, "next": 1, "days": 1, "day": 1},
    "calendar_action": {"book": 3, "missing time": 0},
}
DIALOGUE = {
    "complete": 1,
    "select": 1,
    "repeat": 0,
    "group": 0,
    "chat": 0,
    "notes": 0,
    "brief": 0,
    "clarify": 0,
}


def validate_target(intent: str, target: dict) -> None:
    if "operation" in target:
        op = target["operation"]
        args = target.get("arguments")
        if (
            set(target) != {"operation", "arguments"}
            or not isinstance(op, str)
            or not isinstance(args, list)
        ):
            raise ValueError("Expected operation and arguments.")
        size = OPERATIONS.get(intent, {}).get(op, DIALOGUE.get(op))
        if (
            size is None
            or len(args) not in (size if isinstance(size, tuple) else (size,))
            or not all(
                isinstance(v, str) and v.strip() and len(v) <= 2000 for v in args
            )
        ):
            raise ValueError(
                "Check intent, operation and the number of literal arguments."
            )
        return
    fields = target.copy()
    endpoint = fields.pop("endpoint", None)
    if not isinstance(endpoint, str) or endpoint not in CONTRACTS:
        raise ValueError("Unsupported mapping endpoint.")
    expected, model = CONTRACTS[endpoint]
    if expected != intent:
        raise ValueError("Intent and endpoint do not match.")
    # Validate without injecting defaults or reformatting literal text.
    model.model_validate(fields)
