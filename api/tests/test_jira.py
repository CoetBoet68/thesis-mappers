"""Offline Jira mapping and service dispatch tests. No settings from the host."""

import sys
import unittest
from unittest.mock import Mock, patch

from app.services.jira import map_jira
from app.services.jira_router import ADD, COMMENTS, CREATE, SEARCH, model, route

REF = "2028-03-01T04:05:06Z"


def context(text, ref=REF):
    return map_jira("jira_context", text, ref)


def action(text):
    return map_jira("jira_action", text, REF)


class JiraTests(unittest.TestCase):
    def test_only_approved_endpoints_per_intent(self):
        for intent, prompt in [
            ("jira_context", "Open a Jira bug titled Test"),
            ("jira_action", "Read the comments on TEAM-21"),
            ("github_action", "Comment on TEAM-22: Approved."),
        ]:
            with self.subTest(prompt=prompt):
                self.assertIsNone(map_jira(intent, prompt, REF))
        self.assertEqual(
            set(model()["classes"]), {"clarify", ADD, CREATE, SEARCH, COMMENTS}
        )
        self.assertIsNone(
            route(
                "jira_context", "Read comments on TEAM-21", dict(model(), threshold=1)
            )
        )

    def test_search_terms_and_date_conventions(self):
        self.assertEqual(
            context("Look up bugs mentioning a stuck cursor filed yesterday"),
            {
                "endpoint": SEARCH,
                "issue_types": ["bug"],
                "text": "a stuck cursor",
                "created_from": "2028-02-29T00:00:00Z",
                "created_to": "2028-02-29T23:59:59Z",
            },
        )
        self.assertEqual(
            context('Find Jira stories about "Cache: V2" created on 2020-06-11', None),
            {
                "endpoint": SEARCH,
                "issue_types": ["story"],
                "text": "Cache: V2",
                "created_from": "2020-06-11T00:00:00Z",
                "created_to": "2020-06-11T23:59:59Z",
            },
        )
        self.assertEqual(context("List all Jira issues"), {"endpoint": SEARCH})
        self.assertEqual(
            context("Show tasks about team handover"),
            {
                "endpoint": SEARCH,
                "issue_types": ["task"],
                "text": "team handover",
            },
        )

    def test_date_boundaries(self):
        for phrase, lo, hi in [
            ("last week", "2028-02-21", "2028-02-27"),
            ("last month", "2028-02-01", "2028-02-29"),
            ("this week", "2028-02-28", "2028-03-01"),
            ("the last seven days", "2028-02-24", "2028-03-01"),
            ("from 2027-12-31 to 2028-01-03", "2027-12-31", "2028-01-03"),
        ]:
            with self.subTest(phrase=phrase):
                result = context('Find issues mentioning "stale login" ' + phrase)
                self.assertEqual(result["created_from"], lo + "T00:00:00Z")
                self.assertEqual(result["created_to"], hi + "T23:59:59Z")
        mapped = context(
            "Find bugs about caching created today", "2029-01-01T01:00:00+02:00"
        )
        self.assertEqual(mapped["created_from"], "2028-12-31T00:00:00Z")

    def test_relative_numeric_offsets_do_not_become_iso_dates(self):
        for days in ("2", "two"):
            result = context(f"List bugs filed {days} days ago")
            self.assertEqual(result["created_from"], "2028-02-28T00:00:00Z")
            self.assertEqual(result["created_to"], "2028-02-28T23:59:59Z")
        for prompt in (
            "List bugs filed 0 days ago",
            "List bugs filed 4000 days ago",
            "List bugs filed fifty days ago",
            "Show issues filed since 2 days ago",
            "Find tasks in the past 3000 days",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(context(prompt))

    def test_write_terms_used_as_search_nouns(self):
        for text, phrase in (
            ("Check Jira issues for sales report", "sales report"),
            ("Find Jira issues containing service record", "service record"),
        ):
            self.assertEqual(context(text), {"endpoint": SEARCH, "text": phrase})
        self.assertIsNone(context("Show bugs containing logs and open a task"))

    def test_invalid_or_ambiguous_search(self):
        for text in [
            "Which bugs were filed today and yesterday?",
            "Show bugs logged 2027-02-29",
            "Show tasks filed after 2026-03-01",
            "Find bugs from 2026-10-19 to 2026-10-18",
            "Find tasks assigned to me",
            "List issues about security or setup",
            "Show comments on ABC-12 oldest and newest first",
            "Read comments for ABC-33 and ABC-34",
            "Get comments on XY-04",
            "Read comments on ABC-3.5",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(context(text))
        self.assertIsNone(context("Find bugs about caching from today", None))

    def test_comment_key_and_direction(self):
        for suffix, order in [
            ("", None),
            (" oldest first", "ASC"),
            (" newest first", "DESC"),
            (" in descending order", "DESC"),
        ]:
            expected = {"endpoint": COMMENTS, "issue_id": "DUO9-4466"}
            if order:
                expected["orderBy"] = "created " + order
            self.assertEqual(context("Read comments on duo9-4466" + suffix), expected)

    def test_comment_requests_after_a_preface(self):
        for prompt, direction in (
            ("About our demonstration, EX-41 is our ticket. Read its comments.", None),
            (
                "The ticket is ex-41. Please go ahead and list replies, newest first.",
                "DESC",
            ),
            ("Go ahead and show replies to EX-41 oldest first.", "ASC"),
        ):
            expected = {"endpoint": COMMENTS, "issue_id": "EX-41"}
            if direction:
                expected["orderBy"] = f"created {direction}"
            with self.subTest(prompt=prompt):
                self.assertEqual(context(prompt), expected)

    def test_do_not_drop_qualifications_or_second_commands(self):
        for prompt in (
            "Go ahead and list comments on EX-41 by Quinn.",
            "Show comments on EX-41 mentioning renewal.",
            "Read the last 2 comments on EX-41.",
            "Read comments on EX-41 since Monday.",
            "Delete EX-41. Go ahead and list its comments.",
            "List comments on EX-41 and show replies on EX-42.",
            "About our release, EX-41 or EZ-5 is pending. Read its comments.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(context(prompt))

    def test_update_noun_and_literal_comment_body(self):
        expected = {
            "endpoint": ADD,
            "issue_id": "OPS-67",
            "body": "Two checks passed. Next check: 13:15.",
        }
        self.assertEqual(
            action(
                "We reviewed our update. Please put this comment on ops-67: "
                + expected["body"]
            ),
            expected,
        )
        self.assertEqual(
            action("Update ops-67 with note Check dependencies."),
            dict(expected, body="Check dependencies."),
        )
        self.assertIsNone(
            action("Update the story. Add a comment on OPS-67: Approved.")
        )
        self.assertIsNone(action("Update the status of OPS-67 with note Approved."))

    def test_comment_literals(self):
        for command in [
            "Comment on Jira ticket duo9-4466: Check TLS: OK.",
            "Add a comment to DUO9-4466: Check TLS: OK.",
            'Post a reply on duo9-4466 saying "Check TLS: OK."',
        ]:
            with self.subTest(command=command):
                self.assertEqual(
                    action(command),
                    {
                        "endpoint": ADD,
                        "issue_id": "DUO9-4466",
                        "body": "Check TLS: OK.",
                    },
                )

    def test_creation(self):
        for command in [
            "Create a task to refresh the panel",
            'File a Jira task named "refresh the panel"',
            "New task: refresh the panel",
        ]:
            self.assertEqual(
                action(command),
                {
                    "endpoint": CREATE,
                    "issuetype": "task",
                    "summary": "refresh the panel",
                },
            )

    def test_quoted_summary_suffix_and_noun_in_preamble(self):
        for prompt in (
            'Log "Index colour swatches" as a new Jira task.',
            'File a task with title "Index colour swatches" in Jira.',
            'Create a task with "Index colour swatches" as the title.',
            'Record "Index colour swatches" as the exact summary of a new Jira task.',
            'Create a task with "Index colour swatches" as its exact title.',
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    action(prompt),
                    {
                        "endpoint": CREATE,
                        "issuetype": "task",
                        "summary": "Index colour swatches",
                    },
                )
        self.assertEqual(
            action(
                'For the log. Add "Run at 20:00. Send results." as a comment on EX-120.'
            ),
            {
                "endpoint": ADD,
                "issue_id": "EX-120",
                "body": "Run at 20:00. Send results.",
            },
        )
        self.assertIsNone(
            action('Create a task with title "A" in Jira and close the old one.')
        )

    def test_empty_field_instructions_are_not_text(self):
        for prompt in (
            "Open a story for our product team with the title deliberately left empty.",
            "Create a bug with the summary left entirely blank.",
            "Add a comment to DX-7: [TBD]",
            "Comment on DX-7: ...",
            "Create a task with the title unspecified.",
            "Create a task for the backlog without a summary.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(action(prompt))

    def test_type_after_summary_and_historical_action(self):
        for prompt in (
            'Enter a new task under the title "Rebuild index".',
            'Make "Rebuild index" the title for a Jira task.',
            'Use "Rebuild index" as the summary of a new Jira task.',
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    action(prompt),
                    {
                        "endpoint": CREATE,
                        "issuetype": "task",
                        "summary": "Rebuild index",
                    },
                )
        expected = context('Find stories about "stale links" filed yesterday')
        self.assertIsNotNone(expected)
        self.assertEqual(
            context('What stories did we file yesterday that include "stale links"?'),
            expected,
        )

    def test_unambiguous_sort_phrases_and_conflicts(self):
        for phrase, direction in (
            ("increasing order of creation", "ASC"),
            ("decreasing order by creation time", "DESC"),
            ("from newest to oldest", "DESC"),
            ("from earliest to latest", "ASC"),
            ("in reverse chronological order", "DESC"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    context("Show comments on ABC-7 in " + phrase),
                    {
                        "endpoint": COMMENTS,
                        "issue_id": "ABC-7",
                        "orderBy": "created " + direction,
                    },
                )
        for phrase in (
            "increasing and decreasing",
            "newest and oldest first",
            "sorted by author",
        ):
            self.assertIsNone(context("Show comments on ABC-7 " + phrase))

    def test_meeting_nouns_do_not_disable_action_guards(self):
        self.assertEqual(
            action('Respond to the thread on A-2 with "Ready."'),
            {"endpoint": ADD, "issue_id": "A-2", "body": "Ready."},
        )
        self.assertEqual(
            action("We have an update about migration. Post a reply on A-2: Done."),
            {"endpoint": ADD, "issue_id": "A-2", "body": "Done."},
        )
        self.assertIsNone(action("Update the customer. Post a reply on A-2: Done."))
        self.assertIsNone(
            action('To close this issue, leave "Done." in the comments on A-2.')
        )
        self.assertIsNone(
            action('Close ticket A-2 and post "Done." as a reply to A-2.')
        )

    def test_decline_uncertain_writes(self):
        for text in [
            "Comment on ABC-2:",
            "Add a comment: Please check this.",
            "Comment on ABC-2 and DEF-3: Approved",
            "Comment on ABC-0: OK",
            "Comment on ABC-2.5: OK",
            "Comment on ABC-2: Approved. Also make a task",
            "Please don't comment on ABC-1: Check it",
            "Create a bug called Alpha. Scrap that.",
            'Create a task called "Plan" and assign to Sam',
            'Create a task called "Plan" due tomorrow',
            'Create a task called "Plan" or "Report"',
            "File a bug for ",
            'Create an issue named "Plan"',
            "Delete task: Test",
            "Create a task: " + "x" * 256,
            "Comment on AB-1: " + "x" * 4097,
        ]:
            with self.subTest(text=text[:80]):
                self.assertIsNone(action(text))


class ServiceTests(unittest.TestCase):
    def test_all_intents_use_flan_including_jira(self):
        from app.services import neural

        config = Mock()
        config.settings.model_cache_dir = "/tmp"
        with patch.dict(sys.modules, {"app.core.config": config}):
            from app.services import model_loader as loader

            tokenizer = Mock()
            tokenizer.encode.return_value = [1, 2]
            with (
                patch.object(loader, "load_model"),
                patch.object(loader, "_TOKENIZER", tokenizer),
                patch.object(
                    neural, "decode", return_value=['["clarify"]']
                ) as inference,
            ):
                for intent in (
                    "jira_action",
                    "jira_context",
                    "github_action",
                    "github_context",
                    "calendar_action",
                    "calendar_context",
                ):
                    raw, obj, seconds = loader.infer_mapping(
                        intent, "Comment on DX-12: Draft.", REF
                    )
                    self.assertEqual(obj, {"operation": "clarify", "arguments": []})
                    self.assertEqual(
                        inference.call_args.args[2],
                        [intent + " | - | Comment on DX-12: Draft."],
                    )
                    self.assertGreaterEqual(seconds, 0)
                self.assertEqual(inference.call_count, 6)
