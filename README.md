# test-accounts

Test scenario database for agent testing. Manages personas with demographics, communication styles, and starting chat histories.

## Setup

```bash
uv sync
baml-cli generate   # regenerate baml_client/ (gitignored)
```

Requires `GOOGLE_API_KEY` and `ANTHROPIC_API_KEY` in env.

## Usage

```bash
python cli.py seed                    # populate with 5 built-in personas
python cli.py list                    # table view
python cli.py show <id>               # full detail + chat history
python cli.py create <description>    # AI-powered creation (see below)
python cli.py tui                     # interactive TUI
python tui.py                         # same thing
```

## Architecture

### Data layer

CSV with JSON-serialized chat history column. Embeddings stored in a JSON sidecar file.

```
models.py          Pydantic schema (TestScenario, ChatMessage, Gender)
                   CSV load/save helpers
embeddings.py      EmbeddingStore — Google gemini-embedding-001
                   Cosine similarity, batch embed, sidecar persistence
scenarios.csv      The data
scenarios_embeddings.json
```

### AI layer

BAML functions in `baml_src/persona_agent.baml`, all using `google-ai/gemini-2.5-flash`.

| Function | Purpose |
|---|---|
| `ScorePersona` | Score one candidate vs request (1-10) |
| `AssessContext` | Decide if description needs more detail, generate follow-up questions |
| `GeneratePersona` | Create persona + 5-8 message chat history from enriched context |
| `CloneAndModifyPersona` | Fork an existing persona with modifications |

### Create flow

Two-stage matching, context interview, then generation.

```mermaid
flowchart TD
    A[User describes persona] --> B[Stage 1: Embedding recall]
    B -->|threshold 0.45, top 50| C{Candidates?}
    C -->|none| F
    C -->|yes| D["Stage 2: LLM scoring (async parallel)"]
    D -->|score >= 6| E{Similar matches?}
    E -->|yes| U{User choice}
    E -->|none| F
    U -->|use| DONE[Show existing]
    U -->|clone| MOD[Ask modifications] --> F
    U -->|new| F

    F[Context interview] --> G[AssessContext]
    G -->|sufficient| H[Generate]
    G -->|needs detail| I[Ask questions]
    I -->|answers| G
    I -->|user: done| H

    H --> J[Show result] --> K{Save?}
    K -->|yes| L[Write CSV + embed]
    K -->|no| M[Discard]
```

### Matching pipeline

Embeddings for recall, LLM for precision. Avoids O(n) LLM calls across the full DB.

```mermaid
flowchart LR
    Q[Query text] --> EMB[Embed query]
    EMB --> COS[Cosine similarity vs all stored vectors]
    COS -->|top k above threshold| CANDIDATES
    CANDIDATES --> PAR["ScorePersona x N (async gather)"]
    PAR --> RANK[Filter score >= 6, sort descending]
```

### Context interview

Iterative enrichment loop. The LLM decides when it has enough to generate realistic dialogue.

```mermaid
flowchart TD
    A[Request + gathered context] --> B[AssessContext]
    B -->|has_enough_context: true| C[Proceed to generation]
    B -->|has_enough_context: false| D[Show up to 3 questions]
    D --> E[User answers / skips / done]
    E -->|answered| F[Append Q&A to gathered context]
    F --> A
    E -->|done| C
```

Skipped questions are recorded as `[user skipped]` so the LLM won't re-ask them.

### File map

```
cli.py              CLI entry point — seed, list, show, add, remove, dump, create, tui
tui.py              Textual TUI — table, detail modal, create modal with Q&A UI
models.py           Pydantic models + CSV I/O
embeddings.py       Embedding store (Google GenAI)
baml_src/
  persona_agent.baml  ScorePersona, AssessContext, GeneratePersona, CloneAndModifyPersona
  clients.baml        LLM client configs
  generators.baml     BAML codegen config
baml_client/          Generated (gitignored) — run baml-cli generate
```
