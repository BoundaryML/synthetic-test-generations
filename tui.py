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
    DataTable,
    Footer,
    Header,
    Input,
    Label,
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
        width: 100;
        max-height: 90%;
        background: $surface;
        border: thick $accent;
        padding: 1 2;
    }
    #create-input {
        margin-bottom: 1;
    }
    #create-log {
        height: auto;
        max-height: 30;
        min-height: 5;
        border: round $primary;
        padding: 0 1;
        margin-top: 1;
    }
    #match-actions {
        margin-top: 1;
        height: auto;
    }
    #match-actions Label {
        margin-bottom: 0;
    }
    #action-input {
        margin-top: 1;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._scenarios: list[TestScenario] = []
        self._store: EmbeddingStore | None = None
        self._ranked: list[tuple[TestScenario, object, float]] = []
        self._phase = "describe"  # describe -> matching -> choose -> modify -> generating -> confirm

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="create-box"):
            yield Label("[bold]Create New Persona[/bold]")
            yield Label("[dim]Describe the persona you want:[/dim]")
            yield Input(id="create-input", placeholder="e.g. a sarcastic teenager who hates homework")
            yield RichLog(id="create-log", markup=True)
            with Vertical(id="match-actions"):
                pass
            yield Input(id="action-input", placeholder="", classes="hidden")

    def on_mount(self) -> None:
        self._scenarios = load_scenarios(DB_PATH)
        self._store = EmbeddingStore(EMBEDDINGS_PATH)
        self.query_one("#action-input").add_class("hidden")
        self.query_one("#create-input").focus()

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
                    log = self.query_one("#create-log", RichLog)
                    log.write("[dim]Enter the number to clone:[/dim]")
            elif choice == "n":
                self._generate_new()
            else:
                log = self.query_one("#create-log", RichLog)
                log.write("[yellow]Enter u, c, or n[/yellow]")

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
            event.input.disabled = True
            self._run_clone(mod)

        elif event.input.id == "action-input" and self._phase == "confirm":
            choice = event.input.value.strip().lower()
            event.input.value = ""
            if choice == "y":
                self._save_and_close()
            elif choice == "n":
                self.dismiss(None)

    def _ask_modification(self) -> None:
        log = self.query_one("#create-log", RichLog)
        log.write(f"\n[bold]Cloning:[/bold] {self._clone_target.id}")
        inp = self.query_one("#action-input", Input)
        inp.placeholder = "What modifications? (blank = use original request)"
        inp.focus()

    def _use_existing(self) -> None:
        if len(self._ranked) == 1:
            self.dismiss(None)
            self.app.push_screen(DetailScreen(self._ranked[0][0]))
        else:
            log = self.query_one("#create-log", RichLog)
            log.write("[dim]Showing top match.[/dim]")
            self.dismiss(None)
            self.app.push_screen(DetailScreen(self._ranked[0][0]))

    @work(thread=True)
    def _run_matching(self) -> None:
        log = self.query_one("#create-log", RichLog)
        log.write("\n[dim]Stage 1: Embedding search...[/dim]")

        n = self._store.ensure_embedded(self._scenarios)
        if n:
            log.write(f"[dim]  Embedded {n} new scenario(s).[/dim]")

        matches = self._store.find_similar(
            self._request, self._scenarios,
            threshold=EMBEDDING_THRESHOLD, top_k=EMBEDDING_TOP_K,
        )

        if not matches:
            log.write("[dim]No embedding candidates. Generating new persona...[/dim]")
            self.app.call_from_thread(self._generate_new)
            return

        log.write(f"[dim]  Found {len(matches)} candidate(s).[/dim]")
        log.write(f"[dim]Stage 2: LLM scoring ({len(matches)} calls in parallel)...[/dim]")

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
            log.write("[dim]No strong LLM matches. Generating new persona...[/dim]")
            self.app.call_from_thread(self._generate_new)

    @work(thread=True)
    def _generate_new(self) -> None:
        log = self.query_one("#create-log", RichLog)
        log.write("\n[dim]Generating new persona...[/dim]")

        existing_ids = [s.id for s in self._scenarios]
        loop = asyncio.new_event_loop()
        try:
            generated = loop.run_until_complete(
                _generate_persona_async(self._request, existing_ids)
            )
        finally:
            loop.close()

        self._generated_scenario = _to_test_scenario(generated)
        self._show_generated(generated)

    @work(thread=True)
    def _run_clone(self, modification: str) -> None:
        log = self.query_one("#create-log", RichLog)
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
                _clone_persona_async(original, modification, existing_ids)
            )
        finally:
            loop.close()

        self._generated_scenario = _to_test_scenario(cloned)
        self._show_generated(cloned)

    def _show_generated(self, gen) -> None:
        log = self.query_one("#create-log", RichLog)
        log.write(f"\n[bold green]Generated Persona:[/bold green]")
        log.write(f"  [bold]ID:[/bold]      {gen.id}")
        log.write(f"  [bold]Persona:[/bold] {gen.persona}")
        log.write(f"  [bold]Age:[/bold]     {gen.age}  [bold]Gender:[/bold] {gen.gender}")
        log.write(f"  [bold]Chat:[/bold]")
        for msg in gen.chat_history:
            color = "cyan" if msg.role == "user" else "green"
            log.write(f"    [{color}][{msg.role}][/{color}] {msg.content}")

        log.write("\n[bold]Save this persona? (y/n)[/bold]")
        self._phase = "confirm"
        inp = self.query_one("#action-input", Input)
        inp.remove_class("hidden")
        inp.disabled = False
        inp.placeholder = "y / n"
        self.app.call_from_thread(inp.focus)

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


async def _generate_persona_async(request: str, avoid_ids: list[str]):
    from baml_client.async_client import b as ab
    return await ab.GeneratePersona(request=request, avoid_ids=avoid_ids)


async def _clone_persona_async(original, modification_request: str, avoid_ids: list[str]):
    from baml_client.async_client import b as ab
    return await ab.CloneAndModifyPersona(
        original_persona=original,
        modification_request=modification_request,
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
