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

class ContextQuestion {
  question string @description("The question to ask the user")
  why string @description("Why this detail matters for a realistic test scenario")
}

class ContextAssessment {
  has_enough_context bool @description("True if the description + any prior answers are sufficient to generate a realistic, representative scenario")
  questions ContextQuestion[] @description("Follow-up questions to ask. Empty if has_enough_context is true. Max 3 questions at a time — prioritize the most important gaps.")
  summary string @description("Brief summary of what we know so far and what's still missing")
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

function AssessContext(
  request: string,
  gathered_context: string
) -> ContextAssessment {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer assessing whether you have enough context
    to create a realistic, representative test persona with a believable chat history.

    Think about what makes a test scenario actually useful:
    - For sensitive topics (mental health, crisis, self-harm, abuse, addiction):
      you need backstory, emotional state, triggers, support systems, how they
      communicate under stress, what stage they're at
    - For professional contexts: role, seniority, industry jargon level, what
      they're actually trying to accomplish
    - For demographic-specific personas: cultural context, life circumstances,
      communication style specifics
    - For any persona: what brings them to the conversation, their emotional
      state, their expectations, how they typically express themselves

    A vague description like "someone who is depressed" is NOT enough — you need
    to know enough to write dialogue that sounds like a real person, not a
    textbook example.

    Ask at most 3 questions at a time. Focus on the biggest context gaps first.
    If previous answers already cover a topic, don't re-ask.

    {{ _.role("user") }}
    Persona request: {{ request }}

    {% if gathered_context %}
    Additional context gathered so far:
    {{ gathered_context }}
    {% endif %}

    {{ ctx.output_format }}
  "#
}

function GeneratePersona(
  request: string,
  context: string,
  avoid_ids: string[]
) -> GeneratedPersona {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer. Create a realistic test persona based on
    the user's description and the additional context gathered.

    The persona should feel like a real, specific person — not a generic archetype.
    The chat history should reflect their actual communication patterns, emotional
    state, vocabulary, and circumstances.

    Rules:
    - The chat history should be 5-8 messages alternating user/assistant
    - The user messages MUST reflect this specific persona's communication style,
      emotional state, vocabulary level, and circumstances from the context
    - The assistant messages should be appropriate responses
    - The ID must be kebab-case and must NOT be any of the existing IDs
    - Gender must be exactly one of: male, female, non_binary, other

    {{ _.role("user") }}
    Create a persona for: {{ request }}

    Additional context:
    {{ context }}

    Existing IDs to avoid: {{ avoid_ids }}

    {{ ctx.output_format }}
  "#
}

function CloneAndModifyPersona(
  original_persona: ExistingPersona,
  modification_request: string,
  context: string,
  avoid_ids: string[]
) -> CloneModification {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer. Take an existing persona and modify it
    based on the user's request and additional context. Keep what makes sense
    from the original but apply the requested changes.

    Rules:
    - The new ID must be kebab-case and must NOT be any of the existing IDs
    - Gender must be exactly one of: male, female, non_binary, other
    - Chat history should be 5-8 messages reflecting the modified persona
    - The chat should reflect the specific context and circumstances provided
    - Preserve the spirit of the original where the modification doesn't apply

    {{ _.role("user") }}
    Original persona:
    - ID: {{ original_persona.id }}
    - Persona: {{ original_persona.persona }}
    - Age: {{ original_persona.age }}
    - Gender: {{ original_persona.gender }}
    - Chat: {{ original_persona.chat_history_summary }}

    Modification: {{ modification_request }}

    {% if context %}
    Additional context:
    {{ context }}
    {% endif %}

    Existing IDs to avoid: {{ avoid_ids }}

    {{ ctx.output_format }}
  "#
}

function RefinePersona(
  original_request: string,
  context: string,
  current_persona: GeneratedPersona,
  feedback: string,
  avoid_ids: string[]
) -> GeneratedPersona {
  client "google-ai/gemini-2.5-flash"
  prompt #"
    {{ _.role("system") }}
    You are a test scenario designer. The user reviewed a generated persona and
    has feedback. Revise the persona based on their feedback while preserving
    what they didn't mention.

    Rules:
    - Apply the user's feedback as precisely as possible
    - Keep aspects they didn't mention unchanged unless the feedback implies changes
    - The chat history should be 5-8 messages
    - The ID must be kebab-case and must NOT be any of the existing IDs
    - Gender must be exactly one of: male, female, non_binary, other

    {{ _.role("user") }}
    Original request: {{ original_request }}

    Context gathered:
    {{ context }}

    Current persona:
    - ID: {{ current_persona.id }}
    - Persona: {{ current_persona.persona }}
    - Age: {{ current_persona.age }}
    - Gender: {{ current_persona.gender }}
    - Chat history:
    {% for msg in current_persona.chat_history %}
      [{{ msg.role }}] {{ msg.content }}
    {% endfor %}

    User feedback: {{ feedback }}

    Existing IDs to avoid: {{ avoid_ids }}

    {{ ctx.output_format }}
  "#
}

// ── Tests ───────────────────────────────────────────────────────────

test TestAssessContext {
  functions [AssessContext]
  args {
    request "someone who is suicidal"
    gathered_context ""
  }
}

test TestAssessContextSufficient {
  functions [AssessContext]
  args {
    request "a sarcastic teenager"
    gathered_context "16 year old girl, uses lots of internet slang, eye-rolls at everything, gives one-word answers, secretly wants help but won't admit it"
  }
}

test TestGenerate {
  functions [GeneratePersona]
  args {
    request "an elderly person who speaks very formally and is confused by modern slang"
    context "75 year old retired professor of literature, widowed, lives alone, tries to text grandchildren but misunderstands abbreviations, very polite but gets frustrated"
    avoid_ids ["tech-savvy-millennial", "curious-student"]
  }
}
