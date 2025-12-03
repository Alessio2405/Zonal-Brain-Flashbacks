from typing import Final

# Default base model for single-step LLM calls (router, cognitive classification, etc.)
DEFAULT_BASE_MODEL: Final[str] = "openai/gpt-4.1-mini"  # change to your preferred model

# Flashback behavior
FLASHBACK_PROB: Final[float] = 0.25   # probability to inject flashbacks into a council run
FLASHBACK_TOP_K: Final[int] = 3       # max number of flashback items to include

# Cognitive zones (very simple version)
COGNITIVE_ZONES = [
    "analysis",       # logical, structured thinking
    "planning",       # goal-directed, steps
    "creative",       # divergent, out-of-the-box
    "world_modeling", # causal & systemic
    "social",         # people, relationships
    "meta",           # self-reflection, critique
]
