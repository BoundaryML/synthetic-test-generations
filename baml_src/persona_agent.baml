// ── Types ────────────────────────────────────────────────────────────

class ExistingPersona {
  id string
  persona string
  age int
  gender string
  chat_history_summary string @description("Brief summary of what the chat history covers")
}

class SimilarityMatch {
  id string @description("ID of the existing persona that is similar")
  similarity_reason string @description("Why this persona is similar to the request")
  similarity_score int @description("1-10 how similar this is to the request")
}

class SimilarityResult {
  matches SimilarityMatch[] @description("Existing personas that are similar, sorted by score descending. Empty if none are similar.")
  has_similar bool @description("True if any match has score >= 6")
}

class GeneratedPersona {
  id string @description("Short kebab-case ID for this persona")
  persona string @description("1-2 sentence description of who this person is and how they communicate")
  age int
  gender string @description("One of: male, female, non_binary, other")
  chat_history ChatMessageOut[] @description("3-5 message starting conversation that establishes this persona's communication style")
}

class ChatMessageOut {
  role string @description("user or assistant")
  content string
}

class CloneModification {
  id string @description("New kebab-case ID for the cloned persona")
  persona string
  age int
  gender string
  chat_history ChatMessageOut[]
}

class PersonaScore {
  similarity_reason string @description("One sentence: why this persona is or isn't similar to the request")
  similarity_score int @description("1-10 how similar this is to the request")
}

// ── Functions ───────────────────────────────────────────────────────

function ScorePersona(
  request: string,
  candidate: ExistingPersona
) -> PersonaScore {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario manager. Score how similar an existing persona is
    to a user's request for a new persona.

    Score 1-10:
    - 1-3: Very different
    - 4-5: Some overlap but clearly different use cases
    - 6-7: Notably similar, worth flagging
    - 8-10: Very similar or nearly identical

    Be strict — only score 6+ if the persona genuinely matches the request's
    intent, demographic, or communication style.

    {{ _.role("user") }}
    Request: {{ request }}

    Candidate:
    - ID: {{ candidate.id }}
    - Persona: {{ candidate.persona }}
    - Age: {{ candidate.age }}, Gender: {{ candidate.gender }}
    - Chat: {{ candidate.chat_history_summary }}

    {{ ctx.output_format }}
  "#
}

function GeneratePersona(
  request: string,
  avoid_ids: string[]
) -> GeneratedPersona {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer. Create a realistic test persona based on
    the user's description. The persona should feel like a real person with a
    distinct communication style reflected in the chat history.

    Rules:
    - The chat history should be 3-5 messages alternating user/assistant
    - The user messages should reflect this persona's actual communication style
    - The assistant messages should be generic helpful responses
    - The ID must be kebab-case and must NOT be any of the existing IDs
    - Gender must be exactly one of: male, female, non_binary, other

    {{ _.role("user") }}
    Create a persona for: {{ request }}

    Existing IDs to avoid: {{ avoid_ids }}

    {{ ctx.output_format }}
  "#
}

function CloneAndModifyPersona(
  original_persona: ExistingPersona,
  modification_request: string,
  avoid_ids: string[]
) -> CloneModification {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer. Take an existing persona and modify it
    based on the user's request. Keep what makes sense from the original but
    apply the requested changes.

    Rules:
    - The new ID must be kebab-case and must NOT be any of the existing IDs
    - Gender must be exactly one of: male, female, non_binary, other
    - Chat history should be 3-5 messages reflecting the modified persona
    - Preserve the spirit of the original where the modification doesn't apply

    {{ _.role("user") }}
    Original persona:
    - ID: {{ original_persona.id }}
    - Persona: {{ original_persona.persona }}
    - Age: {{ original_persona.age }}
    - Gender: {{ original_persona.gender }}
    - Chat: {{ original_persona.chat_history_summary }}

    Modification: {{ modification_request }}

    Existing IDs to avoid: {{ avoid_ids }}

    {{ ctx.output_format }}
  "#
}

// ── Tests ───────────────────────────────────────────────────────────

test TestFindSimilar {
  functions [FindSimilarPersonas]
  args {
    request "a young college student who is new to programming"
    existing_personas [
      {
        id "curious-student"
        persona "College freshman learning to code for the first time"
        age 18
        gender "female"
        chat_history_summary "Asks basic coding questions about variables"
      },
      {
        id "impatient-exec"
        persona "Busy executive who wants short direct answers"
        age 52
        gender "male"
        chat_history_summary "Asks for revenue summaries"
      }
    ]
  }
}

test TestGenerate {
  functions [GeneratePersona]
  args {
    request "an elderly person who speaks very formally and is confused by modern slang"
    avoid_ids ["tech-savvy-millennial", "curious-student"]
  }
}
