#!/usr/bin/env python3
"""TUI for managing test scenarios."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Static,
)

from embeddings import EmbeddingStore
from models import (
    ChatMessage,
    Gender,
    TestScenario,
    load_scenarios,
    save_scenarios,
)

DB_PATH = Path(__file__).parent / "scenarios.csv"
EMBEDDINGS_PATH = Path(__file__).parent / "scenarios_embeddings.json"

EMBEDDING_THRESHOLD = 0.45
EMBEDDING_TOP_K = 50
LLM_SIMILARITY_THRESHOLD = 6


# ── Helpers ──────────────────────────────────────────────────────────


def _summarize_chat(messages: list[ChatMessage]) -> str:
    if not messages:
        return "(no chat history)"
    parts = [f"{m.role}: {m.content[:80]}" for m in messages[:3]]
    return " | ".join(parts)


def _to_test_scenario(gen) -> TestScenario:
    return TestScenario(
        id=gen.id,
        persona=gen.persona,
        age=gen.age,
        gender=Gender(gen.gender),
        chat_history=[ChatMessage(role=m.role, content=m.content) for m in gen.chat_history],
    )


# ── Detail Screen ────────────────────────────────────────────────────


class DetailScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss", "Back"),
        Binding("q", "dismiss", "Back"),
    ]

    DEFAULT_CSS = """
    DetailScreen {
        align: center middle;
    }
    #detail-box {
        width: 90;
        max-height: 80%;
        background: $surface;
        border: thick $accent;
        padding: 1 2;
    }
    #detail-box Label {
        margin-bottom: 1;
    }
    #chat-log {
        height: auto;
        max-height: 20;
        border: round $primary;
        padding: 0 1;
    }
    """

    def __init__(self, scenario: TestScenario) -> None:
        super().__init__()
        self.scenario = scenario

    def compose(self) -> ComposeResult:
        s = self.scenario
        with VerticalScroll(id="detail-box"):
            yield Label(f"[bold]{s.id}[/bold]")
            yield Label(f"[dim]Persona:[/dim] {s.persona}")
            yield Label(f"[dim]Age:[/dim] {s.age}  [dim]Gender:[/dim] {s.gender.value}")
            yield Label(f"\n[dim]Chat History ({len(s.chat_history)} messages):[/dim]")
            log = RichLog(id="chat-log", markup=True)
            yield log

    def on_mount(self) -> None:
        log = self.query_one("#chat-log", RichLog)
        for msg in self.scenario.chat_history:
            color = "cyan" if msg.role == "user" else "green"
            log.write(f"[{color}][{msg.role}][/{color}] {msg.content}")


# ── Delete Confirm Screen ────────────────────────────────────────────


class ConfirmDeleteScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "confirm", "Yes"),
        Binding("n", "cancel", "No"),
        Binding("escape", "cancel", "Cancel"),
    ]

    DEFAULT_CSS = """
    ConfirmDeleteScreen {
        align: center middle;
    }
    #confirm-box {
        width: 60;
        height: auto;
        background: $surface;
        border: thick $error;
        padding: 1 2;
    }
    """

    def __init__(self, scenario_id: str) -> None:
        super().__init__()
        self.scenario_id = scenario_id

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Label(f"Delete [bold red]{self.scenario_id}[/bold red]?")
            yield Label("[dim]y = yes, n/esc = cancel[/dim]")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


# ── Create Screen ────────────────────────────────────────────────────


class CreateScreen(ModalScreen[TestScenario | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
    ]

    DEFAULT_CSS = """
    CreateScreen {
        align: center middle;
    }
    #create-box {
        width: 105;
        max-height: 92%;
        background: $surface;
        border: thick $accent;
        padding: 1 2;
    }
    #create-input {
        margin-bottom: 1;
    }
    #status-log {
        height: auto;
        max-height: 12;
        min-height: 3;
        border: round $primary;
        padding: 0 1;
        margin-top: 1;
    }
    #action-input {
        margin-top: 1;
    }

    /* ── Interview Q&A section ── */
    #qa-section {
        margin-top: 1;
        height: auto;
    }
    #qa-history {
        height: auto;
        max-height: 10;
        border: round $surface-lighten-2;
        padding: 0 1;
        margin-bottom: 1;
    }
    #question-card {
        background: $primary-background;
        border: wide $primary;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
    }
    #question-text {
        text-style: bold;
        margin-bottom: 1;
    }
    #question-why {
        color: $text-muted;
    }
    #question-progress {
        height: auto;
        margin-bottom: 1;
    }
    #qa-input {
        margin-bottom: 1;
    }
    #qa-buttons {
        height: 3;
        margin-bottom: 1;
    }
    #qa-buttons Button {
        margin-right: 1;
    }
    #btn-skip-question {
        background: $warning 30%;
    }
    #btn-done {
        background: $error 30%;
    }
    #review-buttons {
        height: 3;
        margin-top: 1;
    }
    #review-buttons Button {
        margin-right: 1;
    }

    .hidden {
        display: none;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._scenarios: list[TestScenario] = []
        self._store: EmbeddingStore | None = None
        self._ranked: list[tuple[TestScenario, object, float]] = []
        self._phase = "describe"
        # Context interview state
        self._gathered_context = ""
        self._pending_questions: list = []
        self._current_q_index = 0
        self._interview_round = 0
        self._interview_for = "new"  # "new" or "clone"
        self._clone_modification = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="create-box"):
            yield Label("[bold]Create New Persona[/bold]")
            yield Label("[dim]Describe the persona you want:[/dim]")
            yield Input(id="create-input", placeholder="e.g. a sarcastic teenager who hates homework")
            yield RichLog(id="status-log", markup=True)
            yield Input(id="action-input", placeholder="", classes="hidden")

            # ── Interview Q&A section (hidden until needed) ──
            with Vertical(id="qa-section", classes="hidden"):
                yield Static("", id="question-progress")
                yield RichLog(id="qa-history", markup=True)
                with Vertical(id="question-card"):
                    yield Static("", id="question-text")
                    yield Static("", id="question-why")
                yield Input(id="qa-input", placeholder="Your answer...")
                with Horizontal(id="qa-buttons"):
                    yield Button("Submit", id="btn-submit", variant="primary")
                    yield Button("Skip Question", id="btn-skip-question", variant="warning")
                    yield Button("Done, Generate Now", id="btn-done", variant="error")

            # ── Review buttons (hidden until persona generated) ──
            with Horizontal(id="review-buttons", classes="hidden"):
                yield Button("Save", id="btn-save", variant="success")
                yield Button("Give Feedback", id="btn-feedback", variant="primary")
                yield Button("Discard", id="btn-discard", variant="error")

    def on_mount(self) -> None:
        self._scenarios = load_scenarios(DB_PATH)
        self._store = EmbeddingStore(EMBEDDINGS_PATH)
        self.query_one("#create-input").focus()

    # ── Input handlers ───────────────────────────────────────────────

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "create-input" and self._phase == "describe":
            self._request = event.input.value.strip()
            if not self._request:
                return
            event.input.disabled = True
            self._run_matching()

        elif event.input.id == "action-input" and self._phase == "choose":
            choice = event.input.value.strip().lower()
            event.input.value = ""
            if choice == "u":
                self._use_existing()
            elif choice == "c":
                self._phase = "pick_clone"
                if len(self._ranked) == 1:
                    self._clone_target = self._ranked[0][0]
                    self._phase = "modify"
                    self._ask_modification()
                else:
                    self.query_one("#status-log", RichLog).write("[dim]Enter the number to clone:[/dim]")
            elif choice == "n":
                self._generate_new()
            else:
                self.query_one("#status-log", RichLog).write("[yellow]Enter u, c, or n[/yellow]")

        elif event.input.id == "action-input" and self._phase == "pick_clone":
            val = event.input.value.strip()
            event.input.value = ""
            if val.isdigit() and 1 <= int(val) <= len(self._ranked):
                self._clone_target = self._ranked[int(val) - 1][0]
                self._phase = "modify"
                self._ask_modification()

        elif event.input.id == "action-input" and self._phase == "modify":
            mod = event.input.value.strip() or self._request
            event.input.value = ""
            self._clone_modification = mod
            self._interview_for = "clone"
            self.query_one("#action-input").add_class("hidden")
            self._run_interview(f"{self._request} (modifying {self._clone_target.id}: {mod})")

        elif event.input.id == "qa-input" and self._phase == "interview":
            self._submit_answer()

        elif event.input.id == "action-input" and self._phase == "review":
            choice = event.input.value.strip().lower()
            event.input.value = ""
            if choice == "s":
                self._save_and_close()
            elif choice == "f":
                self._phase = "feedback"
                inp = self.query_one("#action-input", Input)
                inp.placeholder = "What would you change?"
                inp.focus()
            elif choice == "d":
                self.dismiss(None)

        elif event.input.id == "action-input" and self._phase == "feedback":
            feedback = event.input.value.strip()
            event.input.value = ""
            if not feedback:
                return
            self.query_one("#action-input", Input).disabled = True
            self._run_refine(feedback)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._phase == "interview":
            if event.button.id == "btn-submit":
                self._submit_answer()
            elif event.button.id == "btn-skip-question":
                self._skip_current_question()
            elif event.button.id == "btn-done":
                self._done_generating()
        elif self._phase == "review":
            if event.button.id == "btn-save":
                self._save_and_close()
            elif event.button.id == "btn-feedback":
                self._phase = "feedback"
                inp = self.query_one("#action-input", Input)
                inp.remove_class("hidden")
                inp.placeholder = "What would you change?"
                inp.focus()
            elif event.button.id == "btn-discard":
                self.dismiss(None)

    # ── Interview Q&A logic ──────────────────────────────────────────

    def _submit_answer(self) -> None:
        inp = self.query_one("#qa-input", Input)
        answer = inp.value.strip()
        inp.value = ""
        q = self._pending_questions[self._current_q_index]

        entry = f"Q: {q.question}\nA: {answer if answer else '[user skipped]'}"
        self._gathered_context += ("\n\n" if self._gathered_context else "") + entry

        history = self.query_one("#qa-history", RichLog)
        if answer:
            history.write(f"[bold cyan]Q:[/bold cyan] {q.question}")
            history.write(f"[bold green]A:[/bold green] {answer}\n")
        else:
            history.write(f"[bold cyan]Q:[/bold cyan] {q.question}")
            history.write(f"[dim]A: (skipped)[/dim]\n")

        self._advance_question()

    def _skip_current_question(self) -> None:
        q = self._pending_questions[self._current_q_index]
        entry = f"Q: {q.question}\nA: [user skipped]"
        self._gathered_context += ("\n\n" if self._gathered_context else "") + entry

        history = self.query_one("#qa-history", RichLog)
        history.write(f"[bold cyan]Q:[/bold cyan] {q.question}")
        history.write(f"[dim]A: (skipped)[/dim]\n")

        self._advance_question()

    def _advance_question(self) -> None:
        self._current_q_index += 1
        if self._current_q_index < len(self._pending_questions):
            self._show_question()
        else:
            self._run_interview(self._interview_request)

    def _done_generating(self) -> None:
        # Mark all remaining questions as skipped
        for remaining in self._pending_questions[self._current_q_index:]:
            entry = f"Q: {remaining.question}\nA: [user skipped]"
            self._gathered_context += ("\n\n" if self._gathered_context else "") + entry
        self.query_one("#qa-section").add_class("hidden")
        self.query_one("#status-log", RichLog).write("[yellow]Skipping remaining questions.[/yellow]")
        if self._interview_for == "clone":
            self._do_clone()
        else:
            self._do_generate()

    def _show_question(self) -> None:
        q = self._pending_questions[self._current_q_index]
        i = self._current_q_index + 1
        total = len(self._pending_questions)

        self.query_one("#question-progress", Static).update(
            f"[bold]Round {self._interview_round}[/bold]  "
            f"Question [bold]{i}[/bold] of [bold]{total}[/bold]"
        )
        self.query_one("#question-text", Static).update(q.question)
        self.query_one("#question-why", Static).update(f"[dim italic]Why: {q.why}[/dim italic]")
        self.query_one("#qa-input", Input).focus()

    def _enter_interview(self, questions: list) -> None:
        self._pending_questions = questions
        self._current_q_index = 0
        self._phase = "interview"

        self.query_one("#action-input").add_class("hidden")
        self.query_one("#qa-section").remove_class("hidden")
        self._show_question()
        self.query_one("#qa-input", Input).focus()

    # ── Matching / similarity ────────────────────────────────────────

    def _ask_modification(self) -> None:
        self.query_one("#status-log", RichLog).write(f"\n[bold]Cloning:[/bold] {self._clone_target.id}")
        inp = self.query_one("#action-input", Input)
        inp.remove_class("hidden")
        inp.placeholder = "What modifications? (blank = use original request)"
        inp.focus()

    def _use_existing(self) -> None:
        self.dismiss(None)
        self.app.push_screen(DetailScreen(self._ranked[0][0]))

    @work(thread=True)
    def _run_matching(self) -> None:
        log = self.query_one("#status-log", RichLog)
        log.write("\n[dim]Stage 1: Embedding search...[/dim]")

        n = self._store.ensure_embedded(self._scenarios)
        if n:
            log.write(f"[dim]  Embedded {n} new scenario(s).[/dim]")

        matches = self._store.find_similar(
            self._request, self._scenarios,
            threshold=EMBEDDING_THRESHOLD, top_k=EMBEDDING_TOP_K,
        )

        if not matches:
            log.write("[dim]No embedding candidates.[/dim]")
            self.app.call_from_thread(self._generate_new)
            return

        log.write(f"[dim]  Found {len(matches)} candidate(s).[/dim]")
        log.write(f"[dim]Stage 2: LLM scoring ({len(matches)} in parallel)...[/dim]")

        from baml_client.types import ExistingPersona

        emb_scores = {s.id: score for s, score in matches}
        candidates = [
            ExistingPersona(
                id=s.id, persona=s.persona, age=s.age,
                gender=s.gender.value,
                chat_history_summary=_summarize_chat(s.chat_history),
            )
            for s, _ in matches
        ]

        loop = asyncio.new_event_loop()
        try:
            results = loop.run_until_complete(_score_candidates_async(self._request, candidates))
        finally:
            loop.close()

        ranked = []
        for cid, score_result in results:
            if score_result.similarity_score >= LLM_SIMILARITY_THRESHOLD:
                scenario = next((s for s in self._scenarios if s.id == cid), None)
                if scenario:
                    ranked.append((scenario, score_result, emb_scores.get(cid, 0.0)))
        ranked.sort(key=lambda x: x[1].similarity_score, reverse=True)
        self._ranked = ranked

        if ranked:
            log.write(f"\n[bold green]Found {len(ranked)} similar persona(s):[/bold green]\n")
            for i, (s, m, emb) in enumerate(ranked, 1):
                log.write(f"  [bold]{i}.[/bold] [cyan]{s.id}[/cyan] (LLM: {m.similarity_score}/10, emb: {emb:.2f})")
                log.write(f"     {s.persona}")
                log.write(f"     [dim]{m.similarity_reason}[/dim]\n")

            log.write("[bold]\\[u][/bold] Use existing  [bold]\\[c][/bold] Clone with mods  [bold]\\[n][/bold] New")
            self._phase = "choose"
            inp = self.query_one("#action-input", Input)
            inp.remove_class("hidden")
            inp.placeholder = "u / c / n"
            self.app.call_from_thread(inp.focus)
        else:
            log.write("[dim]No strong matches found.[/dim]")
            self.app.call_from_thread(self._generate_new)

    # ── Interview orchestration ──────────────────────────────────────

    def _generate_new(self) -> None:
        self._interview_for = "new"
        self._run_interview(self._request)

    @work(thread=True)
    def _run_interview(self, request: str) -> None:
        self._interview_request = request
        self._interview_round += 1
        log = self.query_one("#status-log", RichLog)
        log.write(f"\n[dim]Assessing context (round {self._interview_round})...[/dim]")

        loop = asyncio.new_event_loop()
        try:
            assessment = loop.run_until_complete(
                _assess_context_async(request, self._gathered_context)
            )
        finally:
            loop.close()

        log.write(f"  [dim]{assessment.summary}[/dim]")

        if assessment.has_enough_context or not assessment.questions:
            log.write("  [green]Context sufficient.[/green]")
            # Hide Q&A section, proceed to generation
            self.query_one("#qa-section").add_class("hidden")
            if self._interview_for == "clone":
                self._do_clone()
            else:
                self._do_generate()
        else:
            log.write(f"[bold yellow]Need {len(assessment.questions)} more detail(s).[/bold yellow]")
            self.app.call_from_thread(self._enter_interview, assessment.questions)

    # ── Generation ───────────────────────────────────────────────────

    @work(thread=True)
    def _do_generate(self) -> None:
        log = self.query_one("#status-log", RichLog)
        log.write("\n[dim]Generating new persona...[/dim]")

        existing_ids = [s.id for s in self._scenarios]
        loop = asyncio.new_event_loop()
        try:
            generated = loop.run_until_complete(
                _generate_persona_async(self._request, self._gathered_context, existing_ids)
            )
        finally:
            loop.close()

        self._generated_scenario = _to_test_scenario(generated)
        self._show_generated(generated)

    @work(thread=True)
    def _do_clone(self) -> None:
        log = self.query_one("#status-log", RichLog)
        log.write("\n[dim]Generating modified clone...[/dim]")

        from baml_client.types import ExistingPersona

        original = ExistingPersona(
            id=self._clone_target.id,
            persona=self._clone_target.persona,
            age=self._clone_target.age,
            gender=self._clone_target.gender.value,
            chat_history_summary=_summarize_chat(self._clone_target.chat_history),
        )
        existing_ids = [s.id for s in self._scenarios]

        loop = asyncio.new_event_loop()
        try:
            cloned = loop.run_until_complete(
                _clone_persona_async(original, self._clone_modification, self._gathered_context, existing_ids)
            )
        finally:
            loop.close()

        self._generated_scenario = _to_test_scenario(cloned)
        self._show_generated(cloned)

    def _show_generated(self, gen) -> None:
        self._current_generated = gen
        log = self.query_one("#status-log", RichLog)
        log.write(f"\n[bold green]Generated Persona:[/bold green]")
        log.write(f"  [bold]ID:[/bold]      {gen.id}")
        log.write(f"  [bold]Persona:[/bold] {gen.persona}")
        log.write(f"  [bold]Age:[/bold]     {gen.age}  [bold]Gender:[/bold] {gen.gender}")
        log.write(f"  [bold]Chat:[/bold]")
        for msg in gen.chat_history:
            color = "cyan" if msg.role == "user" else "green"
            log.write(f"    [{color}][{msg.role}][/{color}] {msg.content}")

        self._phase = "review"
        self.query_one("#qa-section").add_class("hidden")
        self.query_one("#review-buttons").remove_class("hidden")
        inp = self.query_one("#action-input", Input)
        inp.remove_class("hidden")
        inp.disabled = False
        inp.placeholder = "s = save, f = feedback, d = discard"
        self.app.call_from_thread(inp.focus)

    @work(thread=True)
    def _run_refine(self, feedback: str) -> None:
        log = self.query_one("#status-log", RichLog)
        log.write(f"\n[dim]Refining with feedback: {feedback}[/dim]")

        existing_ids = [s.id for s in self._scenarios]
        loop = asyncio.new_event_loop()
        try:
            refined = loop.run_until_complete(
                _refine_persona_async(
                    self._request, self._gathered_context,
                    self._current_generated, feedback, existing_ids,
                )
            )
        finally:
            loop.close()

        self._generated_scenario = _to_test_scenario(refined)
        self._show_generated(refined)

    def _save_and_close(self) -> None:
        scenario = self._generated_scenario
        self._scenarios.append(scenario)
        save_scenarios(self._scenarios, DB_PATH)
        self._store.embed_scenario(scenario)
        self.dismiss(scenario)

    def action_cancel(self) -> None:
        self.dismiss(None)


# ── Async helpers (reused from cli.py) ───────────────────────────────


async def _score_candidates_async(request: str, candidates: list) -> list:
    from baml_client.async_client import b as ab

    async def _score_one(c):
        result = await ab.ScorePersona(request=request, candidate=c)
        return c.id, result

    return list(await asyncio.gather(*[_score_one(c) for c in candidates]))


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


# ── Main App ─────────────────────────────────────────────────────────


class ScenariosApp(App):
    CSS = """
    Screen {
        background: $surface;
    }
    #main-table {
        height: 1fr;
    }
    #status-bar {
        height: 1;
        dock: bottom;
        background: $primary;
        color: $text;
        padding: 0 1;
    }
    .hidden {
        display: none;
    }
    """

    TITLE = "Test Scenarios"
    BINDINGS = [
        Binding("c", "create", "Create"),
        Binding("enter", "view", "View"),
        Binding("d", "delete", "Delete"),
        Binding("r", "refresh", "Refresh"),
        Binding("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield DataTable(id="main-table")
        yield Static("", id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        self._load_table()

    def _load_table(self) -> None:
        table = self.query_one("#main-table", DataTable)
        table.clear(columns=True)
        table.cursor_type = "row"
        table.add_columns("ID", "Persona", "Age", "Gender", "Msgs")

        self._scenarios = load_scenarios(DB_PATH)
        for s in self._scenarios:
            persona = s.persona[:65] + "..." if len(s.persona) > 68 else s.persona
            table.add_row(
                s.id, persona, str(s.age), s.gender.value,
                str(len(s.chat_history)),
                key=s.id,
            )
        self._update_status()

    def _update_status(self) -> None:
        bar = self.query_one("#status-bar", Static)
        bar.update(f" {len(self._scenarios)} scenario(s)  |  c=create  enter=view  d=delete  r=refresh  q=quit")

    def _get_selected_id(self) -> str | None:
        table = self.query_one("#main-table", DataTable)
        if table.row_count == 0:
            return None
        row_key, _ = table.coordinate_to_cell_key(table.cursor_coordinate)
        return str(row_key)

    def action_view(self) -> None:
        sid = self._get_selected_id()
        if not sid:
            return
        scenario = next((s for s in self._scenarios if s.id == sid), None)
        if scenario:
            self.push_screen(DetailScreen(scenario))

    def action_delete(self) -> None:
        sid = self._get_selected_id()
        if not sid:
            return
        self.push_screen(ConfirmDeleteScreen(sid), callback=self._handle_delete)

    def _handle_delete(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        sid = self._get_selected_id()
        if not sid:
            return
        scenarios = load_scenarios(DB_PATH)
        scenarios = [s for s in scenarios if s.id != sid]
        save_scenarios(scenarios, DB_PATH)
        store = EmbeddingStore(EMBEDDINGS_PATH)
        store.remove(sid)
        self._load_table()

    def action_create(self) -> None:
        self.push_screen(CreateScreen(), callback=self._handle_create)

    def _handle_create(self, result: TestScenario | None) -> None:
        self._load_table()
        if result:
            bar = self.query_one("#status-bar", Static)
            bar.update(f" [bold green]Saved '{result.id}'![/bold green]  |  {len(self._scenarios)} scenario(s)")

    def action_refresh(self) -> None:
        self._load_table()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        sid = str(event.row_key.value)
        scenario = next((s for s in self._scenarios if s.id == sid), None)
        if scenario:
            self.push_screen(DetailScreen(scenario))


if __name__ == "__main__":
    ScenariosApp().run()
