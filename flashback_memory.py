from dataclasses import dataclass, field
from typing import List, Optional
import random


@dataclass
class MemoryItem:
    zone: str                # stance zone, e.g. "math", "factual", "fiction"
    cognitive_zone: str      # e.g. "analysis", "creative", ...
    user_query: str
    answer: str
    summary: str             # short summary or truncated question
    embedding: List[float] = field(default_factory=list)  # placeholder for future similarity search


class FlashbackMemory:
    """
    Simple in-memory storage of past episodes.

    v0: random flashbacks only.
    v1+: can add embedding-based similarity search.
    """

    def __init__(self):
        self.items: List[MemoryItem] = []

    def add(self, item: MemoryItem) -> None:
        self.items.append(item)

    def get_random_flashbacks(self, k: int = 1) -> List[MemoryItem]:
        if not self.items:
            return []
        return random.sample(self.items, min(k, len(self.items)))

    # Placeholder for future similarity-based retrieval
    def get_similar_flashbacks(
        self,
        query_embedding: List[float],
        k: int = 3,
    ) -> List[MemoryItem]:
        # TODO: implement cosine similarity over self.items embeddings
        # For now, this method just falls back to random
        return self.get_random_flashbacks(k=k)
