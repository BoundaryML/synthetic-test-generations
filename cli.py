#!/usr/bin/env python3
"""CLI for managing test scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from models import (
    ChatMessage,
    Gender,
    TestScenario,
    load_scenarios,
    save_scenarios,
)

DEFAULT_DB = Path(__file__).parent / "scenarios.csv"


# ── Seed data ────────────────────────────────────────────────────────

SEED_SCENARIOS: list[TestScenario] = [
    TestScenario(
        id="tech-savvy-millennial",
        persona="Tech-savvy software engineer who asks precise, detailed questions",
        age=29,
        gender=Gender.MALE,
        chat_history=[
            ChatMessage(role="user", content="Hey, I need help debugging a race condition in my Go service."),
            ChatMessage(role="assistant", content="Sure — can you describe when the race condition occurs and share the relevant goroutine code?"),
            ChatMessage(role="user", content="It happens when two goroutines write to a shared map concurrently."),
        ],
    ),
    TestScenario(
        id="curious-student",
        persona="College freshman learning to code for the first time, asks basic questions",
        age=18,
        gender=Gender.FEMALE,
        chat_history=[
            ChatMessage(role="user", content="What's a variable? My professor mentioned it but I'm confused."),
            ChatMessage(role="assistant", content="A variable is like a labeled box that stores a value. You give it a name and put data inside."),
            ChatMessage(role="user", content="Oh okay! So like x = 5 means the box named x has 5 in it?"),
        ],
    ),
    TestScenario(
        id="impatient-exec",
        persona="Busy executive who wants short, direct answers with no fluff",
        age=52,
        gender=Gender.MALE,
        chat_history=[
            ChatMessage(role="user", content="Summarize Q3 revenue trends in one sentence."),
            ChatMessage(role="assistant", content="Q3 revenue grew 12% YoY driven by enterprise expansion."),
            ChatMessage(role="user", content="What about churn?"),
        ],
    ),
    TestScenario(
        id="skeptical-researcher",
        persona="Academic researcher who challenges claims and asks for sources",
        age=41,
        gender=Gender.NON_BINARY,
        chat_history=[
            ChatMessage(role="user", content="I've read that transformer models can't truly reason. What's your take?"),
            ChatMessage(role="assistant", content="It depends on how you define reasoning. There's evidence of pattern-matching that mimics reasoning, but whether it constitutes true reasoning is debated."),
            ChatMessage(role="user", content="Can you cite specific papers that support that position?"),
        ],
    ),
    TestScenario(
        id="elderly-newcomer",
        persona="Retired teacher trying to use technology for the first time, needs patient guidance",
        age=72,
        gender=Gender.FEMALE,
        chat_history=[
            ChatMessage(role="user", content="My grandson set up this chat thing for me. How do I use it?"),
            ChatMessage(role="assistant", content="Welcome! You're doing great already. Just type your question here and press Enter, and I'll do my best to help."),
            ChatMessage(role="user", content="Oh wonderful! Can you help me write an email to my book club?"),
        ],
    ),
]


# ── Commands ─────────────────────────────────────────────────────────


def cmd_seed(args: argparse.Namespace) -> None:
    path = Path(args.db)
    existing = load_scenarios(path)
    existing_ids = {s.id for s in existing}
    added = 0
    for s in SEED_SCENARIOS:
        if s.id not in existing_ids:
            existing.append(s)
            added += 1
    save_scenarios(existing, path)
    print(f"Seeded {added} new scenario(s). Total: {len(existing)}.")


def cmd_list(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(Path(args.db))
    if not scenarios:
        print("No scenarios found. Run 'seed' first.")
        return
    print(f"{'ID':<25} {'PERSONA':<50} {'AGE':>4}  {'GENDER':<10} {'MSGS':>4}")
    print("-" * 100)
    for s in scenarios:
        persona_short = s.persona[:47] + "..." if len(s.persona) > 50 else s.persona
        print(f"{s.id:<25} {persona_short:<50} {s.age:>4}  {s.gender.value:<10} {len(s.chat_history):>4}")


def cmd_show(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(Path(args.db))
    match = next((s for s in scenarios if s.id == args.id), None)
    if not match:
        print(f"Scenario '{args.id}' not found.")
        sys.exit(1)

    print(f"ID:      {match.id}")
    print(f"Persona: {match.persona}")
    print(f"Age:     {match.age}")
    print(f"Gender:  {match.gender.value}")
    print(f"\nChat History ({len(match.chat_history)} messages):")
    print("-" * 60)
    for msg in match.chat_history:
        print(f"  [{msg.role}] {msg.content}")


def cmd_add(args: argparse.Namespace) -> None:
    path = Path(args.db)
    scenarios = load_scenarios(path)
    if any(s.id == args.id for s in scenarios):
        print(f"Scenario '{args.id}' already exists.")
        sys.exit(1)

    chat_history: list[ChatMessage] = []
    if args.chat_history:
        raw = json.loads(args.chat_history)
        chat_history = [ChatMessage(**m) for m in raw]

    scenario = TestScenario(
        id=args.id,
        persona=args.persona,
        age=args.age,
        gender=Gender(args.gender),
        chat_history=chat_history,
    )
    scenarios.append(scenario)
    save_scenarios(scenarios, path)
    print(f"Added scenario '{args.id}'.")


def cmd_remove(args: argparse.Namespace) -> None:
    path = Path(args.db)
    scenarios = load_scenarios(path)
    before = len(scenarios)
    scenarios = [s for s in scenarios if s.id != args.id]
    if len(scenarios) == before:
        print(f"Scenario '{args.id}' not found.")
        sys.exit(1)
    save_scenarios(scenarios, path)
    print(f"Removed scenario '{args.id}'. Remaining: {len(scenarios)}.")


def cmd_dump(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(Path(args.db))
    data = [s.model_dump() for s in scenarios]
    print(json.dumps(data, indent=2))


# ── Main ─────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage test scenarios")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to CSV file")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("seed", help="Populate DB with built-in seed scenarios")
    sub.add_parser("list", help="List all scenarios")

    show_p = sub.add_parser("show", help="Show a single scenario in detail")
    show_p.add_argument("id", help="Scenario ID")

    add_p = sub.add_parser("add", help="Add a new scenario")
    add_p.add_argument("id", help="Unique scenario ID")
    add_p.add_argument("--persona", required=True)
    add_p.add_argument("--age", type=int, required=True)
    add_p.add_argument("--gender", required=True, choices=[g.value for g in Gender])
    add_p.add_argument("--chat-history", dest="chat_history", help='JSON array of {role, content} objects')

    rm_p = sub.add_parser("remove", help="Remove a scenario by ID")
    rm_p.add_argument("id", help="Scenario ID")

    sub.add_parser("dump", help="Dump all scenarios as JSON")

    args = parser.parse_args()
    cmd = {
        "seed": cmd_seed,
        "list": cmd_list,
        "show": cmd_show,
        "add": cmd_add,
        "remove": cmd_remove,
        "dump": cmd_dump,
    }
    cmd[args.command](args)


if __name__ == "__main__":
    main()
