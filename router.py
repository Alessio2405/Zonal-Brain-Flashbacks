from typing import Literal
from .llm_client import LLMClient

StanceZoneName = Literal["math", "factual", "fiction"]


async def classify_stance_zone(llm: LLMClient, user_query: str) -> StanceZoneName:
    """
    Classify the user's query into one of: math, factual, fiction.

    Uses the LLM itself as a classifier. You can later add heuristics / rules on top.
    """
    prompt = (
        "You are a classifier.\n"
        "Decide whether the following user query is primarily:\n"
        "- math: numerical, arithmetic, equations, calculations.\n"
        "- factual: real-world facts, explanations, how things work.\n"
        "- fiction: stories, hypotheticals, surreal, 'imagine if', creative narratives.\n\n"
        f"User query: {user_query}\n\n"
        "Answer with exactly one word: math, factual, or fiction."
    )

    text = await llm.complete(system_prompt="", messages=[{"role": "user", "content": prompt}])
    label = text.strip().lower()

    if "math" in label:
        return "math"
    if "fiction" in label:
        return "fiction"
    # default fall-back
    return "factual"
