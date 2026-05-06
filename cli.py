#!/usr/bin/env python3
"""CLI for managing test scenarios."""

from __future__ import annotations

import argparse
import asyncio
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
DEFAULT_EMBEDDINGS = Path(__file__).parent / "scenarios_embeddings.json"

# Stage 1: embedding recall — cast a wide net
EMBEDDING_THRESHOLD = 0.45
EMBEDDING_TOP_K = 50

# Stage 2: LLM ranking — only candidates above this score are shown to the user
LLM_SIMILARITY_THRESHOLD = 6  # out of 10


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


def _get_store(args: argparse.Namespace) -> "EmbeddingStore":
    from embeddings import EmbeddingStore
    emb_path = Path(args.db).with_name("scenarios_embeddings.json")
    return EmbeddingStore(emb_path)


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
    if added:
        store = _get_store(args)
        n = store.ensure_embedded(existing)
        print(f"Seeded {added} new scenario(s), embedded {n}. Total: {len(existing)}.")
    else:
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
    store = _get_store(args)
    store.embed_scenario(scenario)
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
    store = _get_store(args)
    store.remove(args.id)
    print(f"Removed scenario '{args.id}'. Remaining: {len(scenarios)}.")


def cmd_dump(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(Path(args.db))
    data = [s.model_dump() for s in scenarios]
    print(json.dumps(data, indent=2))


# ── AI-powered create ───────────────────────────────────────────────


def _summarize_chat(messages: list[ChatMessage]) -> str:
    if not messages:
        return "(no chat history)"
    parts = [f"{m.role}: {m.content[:80]}" for m in messages[:3]]
    return " | ".join(parts)


def _print_generated(gen) -> None:
    """Print a generated/cloned persona for user review."""
    print(f"\n  ID:      {gen.id}")
    print(f"  Persona: {gen.persona}")
    print(f"  Age:     {gen.age}")
    print(f"  Gender:  {gen.gender}")
    print(f"  Chat History:")
    for msg in gen.chat_history:
        print(f"    [{msg.role}] {msg.content}")


def _to_test_scenario(gen) -> TestScenario:
    """Convert a BAML generated persona into a TestScenario."""
    return TestScenario(
        id=gen.id,
        persona=gen.persona,
        age=gen.age,
        gender=Gender(gen.gender),
        chat_history=[ChatMessage(role=m.role, content=m.content) for m in gen.chat_history],
    )


async def _score_candidates(request: str, candidates: list) -> list:
    """Score all candidates against the request in parallel using async."""
    from baml_client.async_client import b as ab

    async def _score_one(candidate):
        result = await ab.ScorePersona(request=request, candidate=candidate)
        return candidate.id, result

    results = await asyncio.gather(*[_score_one(c) for c in candidates])
    return list(results)


async def _assess_context_async(request: str, gathered_context: str):
    from baml_client.async_client import b as ab
    return await ab.AssessContext(request=request, gathered_context=gathered_context)


async def _generate_persona_async(request: str, context: str, avoid_ids: list[str]):
    from baml_client.async_client import b as ab
    return await ab.GeneratePersona(request=request, context=context, avoid_ids=avoid_ids)


async def _clone_persona_async(original, modification_request: str, context: str, avoid_ids: list[str]):
    from baml_client.async_client import b as ab
    return await ab.CloneAndModifyPersona(
        original_persona=original,
        modification_request=modification_request,
        context=context,
        avoid_ids=avoid_ids,
    )


async def _refine_persona_async(request: str, context: str, current, feedback: str, avoid_ids: list[str]):
    from baml_client.async_client import b as ab
    return await ab.RefinePersona(
        original_request=request,
        context=context,
        current_persona=current,
        feedback=feedback,
        avoid_ids=avoid_ids,
    )


async def _gather_context(request: str) -> str:
    """Interview loop: assess context, ask follow-up questions until sufficient."""
    gathered = ""
    round_num = 0

    while True:
        round_num += 1
        print(f"\nAssessing context (round {round_num})...")
        assessment = await _assess_context_async(request, gathered)

        print(f"  {assessment.summary}")

        if assessment.has_enough_context:
            print("  Context is sufficient.")
            break

        skip_hint = " (type 'done' to skip remaining questions)" if round_num > 1 else ""
        print(f"\n  Need more details ({len(assessment.questions)} question(s)):{skip_hint}\n")
        entries = []
        done = False
        for i, q in enumerate(assessment.questions, 1):
            print(f"  {i}. {q.question}")
            print(f"     [dim reason: {q.why}]")
            answer = input(f"     > ").strip()
            if answer.lower() == "done":
                # Mark remaining questions as skipped so LLM won't re-ask
                for remaining in assessment.questions[i - 1:]:
                    entries.append(f"Q: {remaining.question}\nA: [user skipped]")
                done = True
                break
            elif answer:
                entries.append(f"Q: {q.question}\nA: {answer}")
            else:
                entries.append(f"Q: {q.question}\nA: [user skipped]")

        if entries:
            gathered += ("\n\n" if gathered else "") + "\n\n".join(entries)

        if done:
            print("  Proceeding with what we have.")
            break

    return gathered


async def _review_loop(generated, request, context, existing_ids, scenarios, path, store):
    """Review loop: show generated persona, accept feedback or save."""
    current = generated
    while True:
        _print_generated(current)
        print("\n  [s] Save  [f] Give feedback to revise  [d] Discard")
        choice = input("  > ").strip().lower()

        if choice == "s":
            new_scenario = _to_test_scenario(current)
            scenarios.append(new_scenario)
            save_scenarios(scenarios, path)
            store.embed_scenario(new_scenario)
            print(f"Saved '{current.id}'.")
            return
        elif choice == "f":
            feedback = input("  Feedback: ").strip()
            if not feedback:
                continue
            print("\n  Refining...")
            current = await _refine_persona_async(request, context, current, feedback, existing_ids)
        elif choice == "d":
            print("Discarded.")
            return


def cmd_create(args: argparse.Namespace) -> None:
    asyncio.run(_cmd_create_async(args))


async def _cmd_create_async(args: argparse.Namespace) -> None:
    from baml_client.types import ExistingPersona

    path = Path(args.db)
    scenarios = load_scenarios(path)
    request = " ".join(args.description)
    store = _get_store(args)

    print(f"\nRequest: \"{request}\"")

    # Ensure all existing scenarios are embedded
    n = store.ensure_embedded(scenarios)
    if n:
        print(f"Embedded {n} scenario(s) that were missing vectors.")

    # ── Stage 1: Embedding recall ────────────────────────────────────
    print("Stage 1: Embedding search...")
    embedding_matches = store.find_similar(
        request, scenarios, threshold=EMBEDDING_THRESHOLD, top_k=EMBEDDING_TOP_K,
    )

    existing_ids = [s.id for s in scenarios]

    # ── Stage 2: LLM scoring in parallel (async) ────────────────────
    ranked_matches: list[tuple[TestScenario, object, float]] = []

    if embedding_matches:
        print(f"  Found {len(embedding_matches)} candidate(s) by embedding similarity.")
        print(f"Stage 2: LLM scoring ({len(embedding_matches)} calls in parallel)...")

        emb_scores = {s.id: score for s, score in embedding_matches}

        candidates = [
            ExistingPersona(
                id=s.id,
                persona=s.persona,
                age=s.age,
                gender=s.gender.value,
                chat_history_summary=_summarize_chat(s.chat_history),
            )
            for s, _score in embedding_matches
        ]

        results = await _score_candidates(request, candidates)

        for cid, score_result in results:
            if score_result.similarity_score >= LLM_SIMILARITY_THRESHOLD:
                scenario = next((s for s in scenarios if s.id == cid), None)
                if scenario:
                    ranked_matches.append(
                        (scenario, score_result, emb_scores.get(cid, 0.0))
                    )

        ranked_matches.sort(key=lambda x: x[1].similarity_score, reverse=True)
    else:
        print("  No embedding candidates found.")

    if ranked_matches:
        print(f"\nFound {len(ranked_matches)} similar persona(s):\n")
        for i, (scenario, m, emb_score) in enumerate(ranked_matches, 1):
            print(f"  {i}. [{scenario.id}] (LLM: {m.similarity_score}/10, embedding: {emb_score:.2f})")
            print(f"     {scenario.persona}")
            print(f"     Reason: {m.similarity_reason}\n")

        print("What would you like to do?")
        print("  [u] Use an existing persona (no changes)")
        print("  [c] Clone an existing one with modifications")
        print("  [n] Create a brand new persona anyway")
        print()
        choice = input("Choice [u/c/n]: ").strip().lower()

        if choice == "u":
            if len(ranked_matches) == 1:
                pick = ranked_matches[0][0].id
            else:
                pick_input = input(f"Which one? Enter ID (or number 1-{len(ranked_matches)}): ").strip()
                if pick_input.isdigit() and 1 <= int(pick_input) <= len(ranked_matches):
                    pick = ranked_matches[int(pick_input) - 1][0].id
                else:
                    pick = pick_input

            found = next((s for s in scenarios if s.id == pick), None)
            if not found:
                print(f"Persona '{pick}' not found.")
                sys.exit(1)
            print(f"\nUsing existing persona '{pick}':")
            cmd_show_scenario(found)
            return

        elif choice == "c":
            if len(ranked_matches) == 1:
                pick = ranked_matches[0][0].id
            else:
                pick_input = input(f"Which one to clone? Enter ID (or number 1-{len(ranked_matches)}): ").strip()
                if pick_input.isdigit() and 1 <= int(pick_input) <= len(ranked_matches):
                    pick = ranked_matches[int(pick_input) - 1][0].id
                else:
                    pick = pick_input

            original = next((s for s in scenarios if s.id == pick), None)
            if not original:
                print(f"Persona '{pick}' not found.")
                sys.exit(1)

            mod = input("What modifications do you want? ").strip()
            if not mod:
                mod = request

            # Context interview for the clone
            context = await _gather_context(f"{request} (modifying {pick}: {mod})")

            print("\nGenerating modified clone...")
            original_summary = ExistingPersona(
                id=original.id,
                persona=original.persona,
                age=original.age,
                gender=original.gender.value,
                chat_history_summary=_summarize_chat(original.chat_history),
            )
            cloned = await _clone_persona_async(original_summary, mod, context, existing_ids)
            await _review_loop(cloned, request, context, existing_ids, scenarios, path, store)
            return

        # choice == "n" falls through to generation below

    else:
        print("\nNo similar personas found after ranking.")

    # Context interview
    context = await _gather_context(request)

    # Generate a brand new persona
    print("\nGenerating new persona...")
    generated = await _generate_persona_async(request, context, existing_ids)
    await _review_loop(generated, request, context, existing_ids, scenarios, path, store)


def cmd_tui(args: argparse.Namespace) -> None:
    from tui import ScenariosApp
    ScenariosApp().run()


def cmd_show_scenario(scenario: TestScenario) -> None:
    """Print a scenario (used by both show and create)."""
    print(f"  ID:      {scenario.id}")
    print(f"  Persona: {scenario.persona}")
    print(f"  Age:     {scenario.age}")
    print(f"  Gender:  {scenario.gender.value}")
    print(f"  Chat History ({len(scenario.chat_history)} messages):")
    for msg in scenario.chat_history:
        print(f"    [{msg.role}] {msg.content}")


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

    create_p = sub.add_parser("create", help="AI-powered persona creation (checks for duplicates)")
    create_p.add_argument("description", nargs="+", help="Describe the persona you want")

    sub.add_parser("tui", help="Launch interactive TUI")

    args = parser.parse_args()
    cmd = {
        "seed": cmd_seed,
        "list": cmd_list,
        "show": cmd_show,
        "add": cmd_add,
        "remove": cmd_remove,
        "dump": cmd_dump,
        "create": cmd_create,
        "tui": cmd_tui,
    }
    cmd[args.command](args)


if __name__ == "__main__":
    main()
