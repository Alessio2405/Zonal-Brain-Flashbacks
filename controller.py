from typing import Optional
from .llm_client import LLMClient
from .zones import make_default_zones
from .router import classify_zone
from .flashback_memory import FlashbackMemory, MemoryItem
from .config import FLASHBACK_PROB, FLASHBACK_TOP_K

import random

class ZonalBrainController:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.zones = make_default_zones()
        self.memory = FlashbackMemory()

    async def answer(self, user_query: str) -> str:
        # 1. Choose zone
        zone_name = await classify_zone(self.llm, user_query)
        zone = self.zones[zone_name]

        # 2. Maybe inject a flashback
        flashback_context = ""
        if random.random() < FLASHBACK_PROB:
            flashbacks = self.memory.get_random_flashback(k=FLASHBACK_TOP_K)
            if flashbacks:
                fb_texts = []
                for fb in flashbacks:
                    fb_texts.append(
                        f"- (zone={fb.zone}) Q: {fb.user_query}\n  A: {fb.answer}"
                    )
                flashback_context = (
                    "You suddenly recall some past situations:\n" +
                    "\n".join(fb_texts) +
                    "\n\nUse these only as neutral hints; "
                    "they might reveal mistakes or better ideas, "
                    "but they are not guaranteed to be correct.\n"
                )

        # 3. Build prompt
        system_prompt = zone.system_prompt
        user_content = user_query
        if flashback_context:
            user_content = flashback_context + "\nNow answer this new query:\n" + user_query

        llm_answer = await self.llm.complete(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_content}]
        )

        # 4. Apply local invariants
        final_answer = llm_answer
        if zone.invariant_check is not None:
            final_answer = zone.invariant_check(user_query, llm_answer)

        # 5. Store in memory
        self.memory.add(MemoryItem(
            zone=zone_name,
            user_query=user_query,
            answer=final_answer,
            summary=user_query[:80]  # cheap summary for now
        ))

        return f"[zone={zone_name}]\n{final_answer}"
