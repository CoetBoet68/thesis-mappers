from __future__ import annotations

from typing import Dict

BASE_PROMPTS: Dict[str, str] = {
    "jira_context": (
        "Map Jira context requests to JSON.\n"
        "Endpoints: /jira/issues:search, /jira/issues/comments:list.\n"
        "Use REF_DATE only for relative dates; ignore it for explicit dates or when irrelevant.\n"
        "Decide endpoint + fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
    "jira_action": (
        "Map Jira action requests to JSON.\n"
        "Endpoints: /jira/issues:create, /jira/issues/comments:add.\n"
        "Use REF_DATE only for relative due dates.\n"
        "Fill fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
    "github_context": (
        "Map GitHub context queries to JSON.\n"
        "Endpoints: /github/pulls:get, /github/pulls:list.\n"
        "Use REF_DATE only for relative PR time expressions.\n"
        "Decide endpoint + fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
    "github_action": (
        "Map GitHub action commands to JSON.\n"
        "Endpoint: /github/pulls/comments:create.\n"
        "Use REF_DATE only if timing is relative.\n"
        "Fill fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
    "calendar_context": (
        "Map calendar lookup queries to JSON.\n"
        "Endpoint: /gcal/events:list.\n"
        "Use REF_DATE for relative dates; ignore for explicit ISO dates.\n"
        "Fill fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
    "calendar_action": (
        "Map calendar event-creation commands to JSON.\n"
        "Endpoint: /gcal/events:create.\n"
        "Use REF_DATE for relative dates only.\n"
        "Fill fields ONLY from USER REQUEST.\n"
        "Respond with exactly one JSON object, no extra text."
    ),
}


def build_instruction(intent: str, user_prompt: str, ref_date: str | None = None) -> str:
    base = BASE_PROMPTS.get(intent, "")

    if ref_date:
        return (
            f"{base}\n"
            f"REF_DATE: {ref_date}\n"
            f"INTENT: {intent}\n"
            f"USER REQUEST (BEGIN):\n"
            f"{user_prompt}\n"
            f"USER REQUEST (END)"
        )

    return (
        f"{base}\n"
        f"INTENT: {intent}\n"
        f"USER REQUEST (BEGIN):\n"
        f"{user_prompt}\n"
        f"USER REQUEST (END)"
    )
