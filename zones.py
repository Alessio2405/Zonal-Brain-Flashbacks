from dataclasses import dataclass
from typing import Callable, Optional
from .invariants import math_invariant_check


@dataclass
class Zone:
    name: str
    description: str
    system_prompt: str
    invariant_check: Optional[Callable[[str, str], str]] = None  # (user_query, llm_answer) -> final_answer


def make_default_zones() -> dict:
    """
    Define stance zones:
    - math: strict arithmetic, with math invariants
    - factual: real-world, conservative, no explicit invariants yet
    - fiction: storytelling / hypothetical, invariants off (for now)
    """
    zones = {
        "math": Zone(
            name="math",
            description="Strict arithmetic and simple math.",
            system_prompt=(
                "You are a strict arithmetic and math engine. "
                "Always follow standard arithmetic rules. "
                "Do NOT invent alternative mathematical systems unless explicitly asked, "
                "and if so, clearly mark them as fictional or hypothetical."
            ),
            invariant_check=math_invariant_check,
        ),
        "factual": Zone(
            name="factual",
            description="Factual, real-world questions.",
            system_prompt=(
                "You are a careful factual assistant. "
                "Stick to real-world facts and standard mathematics and physics. "
                "If you are uncertain, say so explicitly."
            ),
            invariant_check=None,  # you can add factual invariants later
        ),
        "fiction": Zone(
            name="fiction",
            description="Stories, hypothetical worlds, fiction.",
            system_prompt=(
                "You are a creative storyteller. "
                "You may bend physical and mathematical rules if it fits the story, "
                "but do not claim that such rules hold in the real world."
            ),
            invariant_check=None,
        ),
    }
    return zones
