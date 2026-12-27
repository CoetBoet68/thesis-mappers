"""Typed Jira extraction. If any required fact is unclear, return no proposal."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta

from .jira_router import (
    ADD,
    COMMENTS,
    CREATE,
    KEY,
    KINDS,
    NOTE,
    QUOTE,
    SEARCH,
    WRITE,
    route,
)

# Do not interpret additional instructions, corrections or negation as a single safe request.
_UNCERTAIN = re.compile(
    r"\b(?:or|either|instead|maybe|except|unless|ignore|never|not|no longer|shouldn[\'’]t|wouldn[\'’]t|don['’]t|do not|"
    r"cancel\w*|scratch that|scrap that|hold off|never mind|nevermind|disregard|forget it|"
    r"stop|wrong ticket|unsure|retract\w*|actually|if|possibly|perhaps|simulate|pretend|"
    r"hypothetically|wrong one|before you|wait(?=[,!])|undo|on hold|leave it|change my mind|without (?:posting|sending|creating|adding))\b",
    re.IGNORECASE,
)
_COMPOUND = re.compile(
    r"\b(?:and|then|also|plus|next|afterwards)\b\s*(?:then\s+|also\s+|please\s+)*"
    r"(?:add|write|open|create|file|raise|log|post|delete|close|move|show|list|schedule|make|another|"
    r"search|comment|send|reply|assign|update|change|edit|remove|reopen)\b",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:the )?day before yesterday|yesterday|today|"
    r"(?:this|last) (?:week|month)|(?:last|past) (?:\d{1,3}|seven|two|three|thirty) days|(?:\d{1,3}|two|three|seven) days ago)\b",
    re.IGNORECASE,
)
_UNSUPPORTED = re.compile(
    r"\b(?:tomorrow|next (?:week|month)|due (?:by|on)|assigned to|assign to|"
    r"priority|status|unresolved|unassigned|overdue|earlier than|later than|since|before \d{4}|"
    r"after \d{4}|last year|in (?:january|february|march|april|may|june|july|august|september|october|november|december)|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b"
    r"|\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b"
    r"|\b(?:days? ago|(?:past|last|next) \w+ days?)\b",
    re.IGNORECASE,
)
_ASC = re.compile(
    r"\b(?:first comments?|oldest|earliest|increasing|ascending|asc|chronological(?:ly)?)\b",
    re.IGNORECASE,
)
_DESC = re.compile(
    r"\b(?:last comments?|newest|latest|most recent|recent first|decreasing|descending|desc|reverse chronological(?:ly)?)\b",
    re.IGNORECASE,
)


def _days(command: str, ref: str | None) -> dict:
    tokens = _DATE.findall(command.lower())
    if _UNSUPPORTED.search(_DATE.sub("", command)) or re.search(
        r"\b(?:before|after|until|since) (?:\d|today|yesterday)|\b(?:past|last|next) \w+ (?:weeks?|months?|years?)\b",
        command,
        re.IGNORECASE,
    ):
        raise ValueError("Unsupported filter")
    if not tokens:
        return {}
    if len(tokens) == 2 and re.search(
        r"\b(?:from|between) \d{4}-\d\d-\d\d (?:to|through|and) \d{4}-\d\d-\d\d\b",
        command,
        re.IGNORECASE,
    ):
        start, end = map(date.fromisoformat, tokens)
    elif len(tokens) != 1:
        raise ValueError("Multiple dates")
    elif re.fullmatch(r"\d{4}-\d\d-\d\d", tokens[0]):
        start = end = date.fromisoformat(tokens[0])
    else:
        if not ref:
            raise ValueError("Missing reference")
        now = datetime.fromisoformat(ref)
        if now.tzinfo:
            now = now.astimezone(UTC)
        today = now.date()
        token = tokens[0]
        if token.endswith("week"):
            monday = today - timedelta(days=today.weekday())
            start, end = (
                (monday, today)
                if token == "this week"
                else (monday - timedelta(days=7), monday - timedelta(days=1))
            )
        elif token.endswith("month"):
            end = today if token == "this month" else today.replace(day=1) - timedelta(days=1)
            start = end.replace(day=1)
        elif token.endswith("days ago"):
            n = token.split()[0]
            count = int(n) if n.isdigit() else {"two": 2, "three": 3, "seven": 7}[n]
            if not count:
                raise ValueError("Invalid day offset")
            start = end = today - timedelta(days=count)
        elif token.endswith("days"):
            n = token.split()[1]
            count = int(n) if n.isdigit() else {"seven": 7, "two": 2, "three": 3, "thirty": 30}[n]
            start, end = today - timedelta(days=count - 1), today
        else:
            start = end = today - timedelta(
                days={
                    "today": 0,
                    "yesterday": 1,
                    "the day before yesterday": 2,
                    "day before yesterday": 2,
                }[token]
            )
    if start > end:
        raise ValueError("Invalid range")
    return {"created_from": f"{start}T00:00:00Z", "created_to": f"{end}T23:59:59Z"}


def _types(text: str) -> list[str]:
    return [
        "story" if value.lower() == "stories" else value.lower() for value in KINDS.findall(text)
    ]


def _term(command: str) -> str | None:
    # Remove temporal qualifiers before searching for the text. In "look for bugs
    # filed today containing X", the first "for" introduces the type, not X.
    text = re.sub(
        r"\b(?:from|between) \d{4}-\d\d-\d\d (?:to|through|and) \d{4}-\d\d-\d\d\b",
        " ",
        command,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:(?:that were |were )?(?:opened|filed|created|logged|raised|dated|reported|added)\s+)?"
        r"(?:(?:from|on|during|for|in)\s+)?" + _DATE.pattern,
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip(" .?!,")
    marker = re.search(
        r"\b(?:about|mention(?:s|ing)?|matching|containing|contain|refer(?:ring)? to|"
        r"related to|concerning|including|with(?: the)?(?: phrase| text| keyword)?|"
        r"regarding|tagged|pertaining to|that include|include)\s+",
        text,
        re.IGNORECASE,
    )
    if marker:
        value = text[marker.end() :]
    else:
        noun = re.search(
            r"\b(?:issues?|tickets?|tasks?|bugs?|features?|story|stories)\b", text, re.IGNORECASE
        )
        tail = text[noun.end() :] if noun else text
        found = re.search(r"(?:\b(?:for|on)\s+|:\s*)(.+)", tail, re.IGNORECASE)
        if not found:
            return None
        value = found[1]
    return re.sub(r"\s+in the (?:text|summary)$", "", value.strip(" .?!,"), flags=re.IGNORECASE)


def _search(command: str, value: str | None, ref: str | None) -> dict | None:
    if KEY.search(command) or NOTE.search(command):
        return None
    kinds = _types(command)
    if len(kinds) > 1 or re.search(
        r"\b(?:epics?|closed|resolved|assigned|unassigned|open (?:bugs|issues|tasks|tickets))\b",
        command,
        re.IGNORECASE,
    ):
        return None
    window = _days(command, ref)
    if value is None:
        value = _term(command)
    if not (
        kinds or value or window or re.search(r"\b(?:issues|tickets)\b", command, re.IGNORECASE)
    ):
        return None
    result = {"endpoint": SEARCH, **window}
    if value:
        result["text"] = value
    if kinds:
        result["issue_types"] = kinds
    return result


def _comments(command: str, key: str) -> dict | None:
    if not NOTE.search(command) or _DATE.search(command) or _UNSUPPORTED.search(command):
        return None
    # This endpoint lists one entire thread. Never broaden a qualified
    # request into an unrestricted list by dropping its author, phrase or cap.
    if re.search(
        r"\b(?:by (?!creat(?:ed|ion)\b)|authored|my|mine|since|mention\w*|contain\w*|matching|"
        r"(?:comments?|repl(?:y|ies)) (?:about|with)|\d+)\b",
        KEY.sub("", command),
        re.IGNORECASE,
    ):
        return None
    # Resolve a single directional phrase before checking for conflicting orders.
    older = r"(?:oldest|earliest|least recent|old)"
    newer = r"(?:newest|latest|most recent|new)"
    order = re.sub(
        rf"\b(?:{newer} (?:to|through) {older}|{older} last|reverse chronological(?:ly)?|reverse time order)\b",
        "descending",
        command,
        flags=re.IGNORECASE,
    )
    order = re.sub(
        rf"\b(?:{older} (?:to|through) {newer}|{newer} last|least recent first)\b",
        "ascending",
        order,
        flags=re.IGNORECASE,
    )
    newest = bool(_DESC.search(order))
    oldest = bool(_ASC.search(order))
    if re.search(
        r"\b(?:alphabetical\w*|by (?:author|user|name|modified|updated))\b", order, re.IGNORECASE
    ):
        return None
    if not (oldest or newest) and re.search(r"\b(?:sort\w*|order(?:ed)?)\b", order, re.IGNORECASE):
        return None
    if newest and oldest:
        return None
    obj = {"endpoint": COMMENTS, "issue_id": key}
    if newest or oldest:
        obj["orderBy"] = "created DESC" if newest else "created ASC"
    return obj


def _write_parts(prompt: str, endpoint: str) -> tuple[str, str] | None:
    if ":" in prompt:
        command, value = prompt.split(":", 1)
        return command, value
    marker = (
        r"\b(?:saying|says|reading|to say|that|with (?:a )?(?:note|comment|message))\s+"
        if endpoint == ADD
        else r"\b(?:named|titled|entitled|called|with (?:the )?(?:exact )?(?:title|summary)|"
        r"use the (?:title|summary))\s+"
    )
    match = re.search(marker, prompt, re.IGNORECASE)
    if match:
        # "Update ABC-1 with note ..." needs the field name to distinguish
        # adding a comment from editing the issue. Never include it in the body.
        named_note = endpoint == ADD and match[0].lower().startswith("with ")
        end = match.end() if named_note else match.start()
        return prompt[:end], prompt[match.end() :]
    if endpoint == CREATE:
        match = re.search(
            r"\b(?:bug|task|feature|story)\s+(?:in jira\s+)?(?:for|to|about)\s+",
            prompt,
            re.IGNORECASE,
        )
        if match:
            return prompt[: match.end()], prompt[match.end() :]
    return None


def _second_command(text: str) -> bool:
    # Allow a meeting preamble but never silently accept a second command.
    # "Log a task" is an action, "in the log" describes the meeting.
    text = re.sub(
        r"\b(?:the|our|a|event|change|activity|audit) log\b", "", text, flags=re.IGNORECASE
    )
    text = re.sub(
        r"\b(?:an|the|our) update(?=[.!?]| (?:for|from|about)\b)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    segments = re.split(r"[.!?]\s+", text)
    commands = re.compile(
        r"\b(?:post|create|file|open|delete|leave|comment|add|write|show|fetch|list|schedule|make|another|"
        r"close|assign|reopen|edit|send|update|reply|change|remove|log|make|raise|search)\b",
        re.IGNORECASE,
    )
    return sum(bool(commands.search(s)) for s in segments) > 1


def _missing_payload(outside: str, value: str) -> bool:
    # Instructions to omit a field and placeholders are not literal values.
    field = r"(?:summary|name|title|body|message|comment|text)"
    empty = r"(?:blank|empty|missing|unset|unspecified|omitted|absent|unknown|undefined|unfilled)"
    if re.search(
        rf"\b(?:(?:without|no|omit|skip|missing|empty|blank) (?:a |the |any )?{field}"
        rf"|{field} (?:is |was |should be |to be |left |kept |deliberately |intentionally |completely |entirely )*{empty}"
        rf"|(?:leave|keep) (?:it|(?:the )?{field}) (?:completely |entirely )?{empty})\b",
        outside,
        re.IGNORECASE,
    ):
        return True
    return not any(c.isalnum() for c in value) or bool(
        re.fullmatch(
            rf"(?:{empty}|tbd|none|null|n/a|to (?:be )?(?:decide|determine|confirm)d|"
            rf"(?:no|without) (?:a |the |any )?{field}|(?:to be |left |kept |completely |entirely )+{empty})",
            value.strip(" .?![]<>()"),
            re.IGNORECASE,
        )
    )


def _read_features(prompt: str) -> str:
    """Disambiguate the grammatical roles of topics for the existing classifier."""
    # A fronted topic before an explicit key describes the conversation.
    # Keep every word for validation. Only the routing features distinguish
    # this use of "about" from a filter after "find tasks about ...".
    if NOTE.search(prompt):
        lead = re.match(r"^about (?:the |our )?[\w -]{1,60},\s+", prompt, re.IGNORECASE)
        if lead and KEY.match(prompt, lead.end()):
            return prompt[len("about ") :]
    # In a simple issue search the second word of a phrase can be a noun
    # such as "record" or "report", even when it also names a write action.
    term = re.fullmatch(
        r"((?:list|find|show|check|get|search) (?:jira )?"
        r"(?:issues|tickets|tasks|features|bugs|stories) (?:containing|mentioning|matching|for) )"
        r"([a-z]+(?: [a-z]+){1,5})[.?]?",
        prompt,
        re.IGNORECASE,
    )
    if term and WRITE.search(term[2]) and not re.search(
        r"\b(?:and|then|also|plus|next|afterwards|my|me|assigned)\b", term[2], re.I
    ):
        return f'{term[1]}"{term[2]}"'
    return prompt


def map_jira(intent: str, prompt: str, ref_date: str | None = None, *, weights=None) -> dict | None:
    """Map one explicit English request. Never fall back to generated ticket IDs or write text."""
    prompt = prompt.strip()
    if not prompt or len(prompt) > 4096 or "\x00" in prompt:
        return None
    routing_text = _read_features(prompt) if intent == "jira_context" else prompt
    endpoint = route(intent, routing_text, weights)
    if not endpoint:
        return None
    literals = list(QUOTE.finditer(prompt))
    if len(literals) > 1:
        return None
    command, value = prompt, None
    if literals:
        match = literals[0]
        value = next(s for s in match.groups() if s is not None).strip()
        command = prompt[: match.start()] + " " + prompt[match.end() :]
    elif endpoint in {ADD, CREATE}:
        parts = _write_parts(prompt, endpoint)
        if not parts:
            return None
        command, value = parts
        value = value.strip()
    if literals and endpoint in {ADD, CREATE}:
        before, after = prompt[: match.start()], prompt[match.end() :]
        if ":" in before and (before.split(":", 1)[1].strip() or after.strip(" .?!")):
            return None
        if (
            after.strip(" .?!")
            and endpoint == ADD
            and not re.fullmatch(r"\s+(?:to|in|on|as)\s+[^\n;:]+[.!?]?", after, re.IGNORECASE)
        ):
            return None
        if endpoint == CREATE and after.strip(" .?!"):
            # Only grammatical titles, type declarations and Jira destinations
            # may follow a quoted summary. Reject unrestricted trailing commands.
            destination = r"(?:to|in|on) (?:our |the )?(?:jira|backlog|board|jira board)"
            kind = r"(?:a |an |the )?(?:new )?(?:jira )?(?:task|story|bug|feature)"
            field = r"(?:its |the |a |this )?(?:exact )?(?:title|summary|name)"
            declaration = rf"(?:as (?:{kind}|{field})|(?:as )?{field} (?:of|for|on) {kind})"
            suffix = rf"(?:{destination}(?: {declaration})?|{declaration}(?: {destination})?)"
            if not re.fullmatch(suffix, after.strip(" .?!"), re.IGNORECASE):
                return None
    if value == "" or re.search('[“”"]', command) or _UNCERTAIN.search(command):
        return None
    outside = QUOTE.sub("", prompt)
    if endpoint == COMMENTS:
        # A sentence-initial lead-in is not a second request. Keep the
        # sentence break so "Delete the issue. Go ahead and list..." fails.
        outside = re.sub(
            r"(^|[.!?]\s+)(?:please )?go ahead and (?=(?:list|show|read|fetch|get|display)\b)",
            r"\1",
            outside,
            flags=re.IGNORECASE,
        )
    if _COMPOUND.search(outside) or _second_command(outside) or ";" in outside:
        return None
    if (
        not literals
        and value
        and (
            _UNCERTAIN.search(value)
            or re.search(r"\b(?:due (?:by|on|tomorrow|today)|assign to)\b", value, re.IGNORECASE)
        )
    ):
        return None
    keys = KEY.findall(command)
    if len(keys) > 1 or (value and KEY.search(value)):
        return None
    if len(re.findall(r"(?<!\w)[a-zA-Z][a-zA-Z0-9_]*-\d+", command)) != len(keys):
        return None
    if endpoint == COMMENTS:
        return _comments(command, keys[0].upper()) if len(keys) == 1 and not value else None
    if endpoint == SEARCH:
        try:
            return _search(command, value, ref_date)
        except (ValueError, OverflowError):
            return None
    if (
        not value
        or _missing_payload(outside, value)
        or _UNSUPPORTED.search(command)
        or _DATE.search(command)
    ):
        return None
    # Only a prefatory clause about the conversation may use this sense
    # of "close". "Close that issue" and a second operation still fail.
    command = re.sub(
        r"^(?:just )?to close (?:this|that|the) (?:topic|discussion|conversation|meeting),\s*",
        "",
        command,
        flags=re.IGNORECASE,
    )
    # A list followed by "by creating ..." is the destination noun.
    command = re.sub(
        r"\b(?:handover|backlog|planning|work|action|to-do) list by (?=creating|filing|opening)",
        "",
        command,
        flags=re.IGNORECASE,
    )
    if re.search(
        r"\b(?:delete|remove|close|move|assign|reopen|edit|resolve|transition|rename|change status)\b",
        command,
        re.IGNORECASE,
    ):
        return None
    if re.search(r"\b(?:show|list|fetch|display|summari[sz]e|read)\b", command, re.IGNORECASE):
        return None
    if endpoint == ADD:
        if (
            len(keys) == 1
            and (
                NOTE.search(command)
                or re.search(r"\b(?:post|put|append|write)\b", command, re.IGNORECASE)
            )
            and (
                WRITE.search(command)
                or re.search(r"\b(?:comment|reply|respond|note|update)\b", command, re.IGNORECASE)
            )
        ):
            return {"endpoint": ADD, "issue_id": keys[0].upper(), "body": value}
        return None
    kinds = _types(command)
    if keys or len(kinds) != 1 or not WRITE.search(command) or len(value) > 255 or "\n" in value:
        return None
    return {"endpoint": CREATE, "issuetype": kinds[0], "summary": value}
