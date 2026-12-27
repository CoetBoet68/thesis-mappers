"""Validate correction contracts without loading models, settings or customer data."""
from datetime import datetime
import unittest

from pydantic import ValidationError

from app.data_models.training import TrainingExampleIn


def mapping(endpoint, **fields):
    return {"endpoint": endpoint, **fields}


REFERENCE = "2030-10-07T04:30:00+02:00"
BASE = {
    "prompt": "  Comments on DEMO-9?  ",
    "ref_date": REFERENCE,
    "intent": "jira_context",
    "target": mapping("/jira/issues/comments:list", issue_id="DEMO-9"),
}


class TrainingTests(unittest.TestCase):
    def test_normalizes_optional_source_and_time_without_changing_content(self):
        item = TrainingExampleIn(**BASE, source=None, created_at="2030-02-01T01:00:00+02:00")
        self.assertEqual(item.prompt, "Comments on DEMO-9?")
        self.assertEqual(item.source, "chat")
        self.assertEqual(item.created_at, datetime(2030, 1, 31, 23, 0))
        self.assertEqual(item.ref_date, datetime(2030, 10, 7, 2, 30))
        self.assertEqual(item.target, BASE["target"])

    def test_rejects_malformed_or_unsupported_fields(self):
        for changed in (
            {"intent": "jira"}, {"intent": ["jira_context"]},
            {"source": ""}, {"prompt": "  \t\n"}, {"prompt": "x\x00y"},
            {"source": "a\x00"}, {"prompt": "x" * 16001},
            {"created_at": "2030-02-30T00:00:00Z"}, {"approved": True},
            {"created_at": "0001-01-01T01:00:00+12:00"},
        ):
            with self.subTest(field=next(iter(changed))), self.assertRaises(ValidationError):
                TrainingExampleIn(**{**BASE, **changed})

    def test_accepts_naive_utc(self):
        item = TrainingExampleIn(**BASE, created_at="2030-01-02T03:04:05")
        self.assertEqual(item.created_at, datetime(2030, 1, 2, 3, 4, 5))

    def test_all_nine_supported_operations(self):
        for intent, target in (
            ("jira_context", mapping("/jira/issues:search", assigned_to_me=True)),
            ("jira_context", mapping("/jira/issues/comments:list", issue_id="DEMO-1", orderBy="created ASC")),
            ("jira_action", mapping("/jira/issues:create", summary="Plan", issuetype="task")),
            ("jira_action", mapping("/jira/issues/comments:add", issue_id="DEMO-1", body="A: b")),
            ("github_context", mapping("/github/pulls:list", pull_filter="requested")),
            ("github_context", mapping("/github/pulls:get", repo="core", pull_number=5)),
            ("github_action", mapping("/github/pulls/comments:create", repo="core", pull_number=2, body="ok")),
            ("calendar_context", mapping("/gcal/events:list", q="", timeMin=REFERENCE)),
            ("calendar_action", mapping("/gcal/events:create", summary="Demo", start=REFERENCE,
                                        end="2030-10-07T03:00:00Z")),
        ):
            with self.subTest(endpoint=target["endpoint"]):
                request = {**BASE, "intent": intent, "target": target}
                self.assertEqual(TrainingExampleIn(**request).target, target)

    def test_rejects_invalid_mapping_fields(self):
        for intent, target in (
            ("jira_context", {}),
            ("jira_context", {"endpoint": []}),
            ("jira_context", mapping("/unsupported")),
            ("jira_action", BASE["target"]),
            ("jira_context", mapping("/jira/issues:search", project="OTHER")),
            ("jira_context", mapping("/jira/issues:search", issue_id="DEMO-1", text="other")),
            ("jira_context", mapping("/jira/issues:search", issue_types="task")),
            ("jira_context", mapping("/jira/issues:search", created_from="nonsense")),
            ("jira_context", mapping("/jira/issues:search", created_from="")),
            ("jira_context", mapping("/jira/issues:search", created_to="9999-12-31")),
            ("jira_context", mapping("/jira/issues/comments:list", issue_id="DEMО-1")),  # Cyrillic О
            ("jira_context", mapping("/jira/issues/comments:list", issue_id="DEMO-0")),
            ("jira_action", mapping("/jira/issues:create", summary="  ", issuetype="bug")),
            ("jira_action", mapping("/jira/issues/comments:add", issue_id="DEMO-9", body="x\x00y")),
            ("github_context", mapping("/github/pulls:list", owner="OTHER")),
            ("github_context", mapping("/github/pulls:list", pull_filter="requested", state="closed")),
            ("github_context", mapping("/github/pulls:get", repo="o/repo", pull_number=1)),
            ("github_context", mapping("/github/pulls:get", repo="core", pull_number=True)),
            ("github_context", mapping("/github/pulls:get", repo="core", pull_number=0)),
            ("github_action", mapping("/github/pulls/comments:create", repo="core", pull_number=1)),
            ("calendar_context", mapping("/gcal/events:list", calendarId="other")),
            ("calendar_context", mapping("/gcal/events:list", timeMin="2030-02-30T10:00:00")),
            ("calendar_context", mapping("/gcal/events:list", timeMin=REFERENCE, timeMax="2030-10-07T06:00:00")),
            ("calendar_action", mapping("/gcal/events:create", summary="Demo", start=None, end=None)),
            ("calendar_action", mapping("/gcal/events:create", summary="Demo", start=REFERENCE,
                                        end="2030-10-07T01:00:00Z")),
        ):
            with self.subTest(intent=intent, target=target), self.assertRaises(ValidationError):
                TrainingExampleIn(**{**BASE, "intent": intent, "target": target})
