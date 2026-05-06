from __future__ import annotations

import csv
import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field


class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    NON_BINARY = "non_binary"
    OTHER = "other"


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "system"
    content: str


class TestScenario(BaseModel):
    id: str
    persona: str = Field(description="Short description of who this person is")
    age: int
    gender: Gender
    chat_history: list[ChatMessage] = Field(default_factory=list)


# ── CSV helpers ──────────────────────────────────────────────────────

CSV_FIELDS = ["id", "persona", "age", "gender", "chat_history"]


def save_scenarios(scenarios: list[TestScenario], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for s in scenarios:
            writer.writerow(
                {
                    "id": s.id,
                    "persona": s.persona,
                    "age": s.age,
                    "gender": s.gender.value,
                    "chat_history": json.dumps(
                        [m.model_dump() for m in s.chat_history]
                    ),
                }
            )


def load_scenarios(path: Path) -> list[TestScenario]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        scenarios: list[TestScenario] = []
        for row in reader:
            scenarios.append(
                TestScenario(
                    id=row["id"],
                    persona=row["persona"],
                    age=int(row["age"]),
                    gender=Gender(row["gender"]),
                    chat_history=[
                        ChatMessage(**m) for m in json.loads(row["chat_history"])
                    ],
                )
            )
        return scenarios
