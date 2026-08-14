#!/usr/bin/env python3
"""
Feedback Triage Pipeline
classify -> prioritize -> judge -> (human review if judge fails) -> route

Matches the system diagram: three sequential Claude calls (each returning a
narrow structured field), a deterministic pass/fail branch read off the
judge's verdict, a human-review step only on failure, and a plain lookup
table for routing. No LLM call is used for routing.
"""

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

MODEL = "claude-opus-5"
TICKETS_FILE = Path(__file__).parent / "tickets.json"

CATEGORIES = ["bug", "feature_request", "complaint", "positive_feedback", "other"]
PRIORITIES = ["critical", "high", "medium", "low"]


def _client():
    # Imported lazily so --mock runs don't need the anthropic package installed.
    import anthropic

    return anthropic.Anthropic()


def _structured_call(client, system, user, schema, mock_value=None):
    """One Claude call constrained to a JSON schema. Returns the parsed dict."""
    if mock_value is not None:
        return mock_value
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


# ---------------------------------------------------------------------------
# Step 1: Classify
# ---------------------------------------------------------------------------

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": CATEGORIES}},
    "required": ["category"],
    "additionalProperties": False,
}

CLASSIFY_SYSTEM = (
    "You triage raw user feedback for a software product. Read the feedback "
    "and assign exactly one category: bug (something is broken), "
    "feature_request (asking for new/changed functionality), complaint "
    "(unhappy about something that isn't a bug), positive_feedback (praise, "
    "no action needed beyond acknowledgment), or other (anything that "
    "doesn't fit, including spam or unclear text)."
)


def classify_category(client, feedback_text, mock=False):
    mock_value = {"category": "bug"} if mock else None
    return _structured_call(
        client, CLASSIFY_SYSTEM, feedback_text, CLASSIFY_SCHEMA, mock_value
    )["category"]


# ---------------------------------------------------------------------------
# Step 2: Assign priority (needs the category — severity means different
# things for a bug than for a complaint)
# ---------------------------------------------------------------------------

PRIORITY_SCHEMA = {
    "type": "object",
    "properties": {"priority": {"type": "string", "enum": PRIORITIES}},
    "required": ["priority"],
    "additionalProperties": False,
}

PRIORITY_SYSTEM_TEMPLATE = (
    "You assign a priority to a piece of user feedback that has already "
    "been categorized as '{category}'. Choose exactly one: critical (data "
    "loss, security issue, or the product is unusable for many users), "
    "high (a real problem blocking normal use for some users, or a "
    "widely-requested capability), medium (a real but non-blocking issue "
    "or a reasonable ask), or low (minor, cosmetic, or a nice-to-have). "
    "Judge severity appropriately for the category: for positive_feedback, "
    "priority should almost always be low."
)


def assign_priority(client, feedback_text, category, mock=False):
    mock_value = {"priority": "high"} if mock else None
    system = PRIORITY_SYSTEM_TEMPLATE.format(category=category)
    return _structured_call(
        client, system, feedback_text, PRIORITY_SCHEMA, mock_value
    )["priority"]


# ---------------------------------------------------------------------------
# Step 3: LLM-as-a-Judge — an independent second pass, not a confidence score
# ---------------------------------------------------------------------------

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["pass", "notes"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = (
    "You are a quality-control reviewer, not the original classifier. Given "
    "a piece of feedback and the category + priority someone else assigned "
    "to it, decide whether that assignment is reasonable. Fail it if the "
    "category is clearly wrong, if the priority doesn't fit the category "
    "(e.g. a cosmetic complaint marked critical), or if the feedback is "
    "genuinely ambiguous and deserves a second look. Otherwise pass it. "
    "In notes, write one short sentence: if you failed it, say why; if you "
    "passed it, you may leave notes empty."
)


def judge(client, feedback_text, category, priority, mock=False):
    mock_value = (
        {"pass": False, "notes": "priority seems too high for this category"}
        if mock
        else None
    )
    user = f"Feedback: {feedback_text}\nAssigned category: {category}\nAssigned priority: {priority}"
    return _structured_call(client, JUDGE_SYSTEM, user, JUDGE_SCHEMA, mock_value)


# ---------------------------------------------------------------------------
# Step 4: Decide — deterministic, reads the judge's verdict, no reasoning
# ---------------------------------------------------------------------------


def needs_human_review(verdict: dict) -> bool:
    return not verdict["pass"]


# ---------------------------------------------------------------------------
# Human review — only reached on judge fail
# ---------------------------------------------------------------------------


def human_review(feedback_text, category, priority, notes):
    print(f"\n  ⚠ Judge flagged this case: {notes}")
    print(f"  Feedback: {feedback_text}")
    print(f"  Proposed -> category: {category}, priority: {priority}")
    if not sys.stdin.isatty():
        print("  (non-interactive run: keeping proposed values, ticket marked needs_review)")
        return category, priority, False
    new_category = input(f"  Corrected category [{category}]: ").strip() or category
    new_priority = input(f"  Corrected priority [{priority}]: ").strip() or priority
    return new_category, new_priority, True


# ---------------------------------------------------------------------------
# Step 5: Route — deterministic lookup, category x priority -> team. No model
# call. First pass was category-only; added priority so bugs/complaints that
# are critical or high go to an escalation queue instead of the regular one.
# ---------------------------------------------------------------------------


def route(category: str, priority: str) -> str:
    urgent = priority in ("critical", "high")
    if category == "bug":
        return "Engineering (Urgent)" if urgent else "Engineering"
    if category == "feature_request":
        return "Product"
    if category == "complaint":
        return "Customer Success (Escalation)" if urgent else "Customer Success"
    if category == "positive_feedback":
        return "Marketing"
    return "Manual Triage"


# ---------------------------------------------------------------------------
# Ticket output (mock ticketing system — writes to a local JSON file)
# ---------------------------------------------------------------------------


def write_ticket(ticket: dict) -> None:
    tickets = []
    if TICKETS_FILE.exists():
        tickets = json.loads(TICKETS_FILE.read_text())
    tickets.append(ticket)
    TICKETS_FILE.write_text(json.dumps(tickets, indent=2))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def triage(client, feedback_text: str, metadata: dict, mock: bool = False) -> dict:
    category = classify_category(client, feedback_text, mock=mock)
    print(f"  1. classify  -> {category}")

    priority = assign_priority(client, feedback_text, category, mock=mock)
    print(f"  2. prioritize -> {priority}")

    verdict = judge(client, feedback_text, category, priority, mock=mock)
    print(f"  3. judge      -> pass={verdict['pass']!r} notes={verdict['notes']!r}")

    human_reviewed = False
    if needs_human_review(verdict):
        category, priority, human_reviewed = human_review(
            feedback_text, category, priority, verdict["notes"]
        )

    team = route(category, priority)
    print(f"  5. route      -> {team}")

    ticket = {
        "feedback_id": str(uuid.uuid4())[:8],
        "text": feedback_text,
        "metadata": metadata,
        "category": category,
        "priority": priority,
        "assigned_team": team,
        "judge_notes": verdict["notes"],
        "human_reviewed": human_reviewed,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_ticket(ticket)
    return ticket


def main():
    parser = argparse.ArgumentParser(description="Triage a piece of user feedback")
    parser.add_argument("feedback", nargs="?", help="Feedback text (omit to be prompted)")
    parser.add_argument("--source", default="cli")
    parser.add_argument("--user-id", default=None)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Skip real API calls; use fixed stub responses to test the pipeline's control flow",
    )
    args = parser.parse_args()

    text = args.feedback or input("Feedback text: ")
    metadata = {"source": args.source, "user_id": args.user_id}

    if not args.mock and not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        print("No ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN set. Run with --mock to test the "
              "pipeline logic without calling the API, or export a key first.", file=sys.stderr)
        sys.exit(1)

    client = _client() if not args.mock else None
    ticket = triage(client, text, metadata, mock=args.mock)

    print("\nticket:")
    print(json.dumps(ticket, indent=2))


if __name__ == "__main__":
    main()
