# zonal_brain/brain_zonal_council.py

from typing import Any, Dict, Tuple, Optional, List
import random

from .config import DEFAULT_BASE_MODEL, FLASHBACK_PROB, FLASHBACK_TOP_K, COGNITIVE_ZONES
from .llm_client import LLMClient
from .zones import make_default_zones, Zone
from .router import classify_stance_zone
from .flashback_memory import FlashbackMemory, MemoryItem

# Import your existing council orchestrator
from council_different_views import run_full_council  # adjust path if needed


class BrainZonalCouncil:
    """
    High-level orchestrator that:
    - Classifies stance (math/factual/fiction).
    - Selects cognitive zones (primary/secondary).
    - Builds IDEA 1 / IDEA 2 descriptions.
    - Retrieves flashbacks and injects them as context.
    - Calls the 3-stage council (run_full_council).
    - Applies local invariants (e.g. math consistency).
    """

    def __init__(
        self,
        base_model_for_meta: str = DEFAULT_BASE_MODEL,
        spiking_config: Optional[Dict[str, Any]] = None,
    ):
        self.llm_meta = LLMClient(base_model_for_meta)
        self.zones: Dict[str, Zone] = make_default_zones()
        self.memory = FlashbackMemory()
        # placeholder for spiking config if you plug in a more complex brain later
        self.spiking_config = spiking_config or {}

    async def _select_cognitive_zones(self, user_query: str) -> Tuple[str, str, Dict[str, float]]:
        """
        Very simple cognitive zone selection inspired by your spiking brain idea.
        For now:
        - Use heuristics + LLM to assign relevance scores to COGNITIVE_ZONES.
        - Add random noise to simulate "spiking".
        """
        # 1. Ask LLM for zone relevance (very simple)
        zone_list_text = ", ".join(COGNITIVE_ZONES)
        prompt = (
            "You are a meta-reasoning classifier.\n"
            "Given a user query, rate the relevance (0.0 to 1.0) of each cognitive mode:\n"
            f"{zone_list_text}.\n\n"
            "Return a JSON object mapping each zone name to a float in [0,1].\n\n"
            f"User query: {user_query}"
        )

        text = await self.llm_meta.complete(system_prompt="", messages=[{"role": "user", "content": prompt}])
        # crude parsing – if LLM misbehaves, we fall back to uniform-then-noise
        import json
        relevance: Dict[str, float] = {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for z in COGNITIVE_ZONES:
                    v = parsed.get(z, 0.5)
                    try:
                        relevance[z] = float(v)
                    except (TypeError, ValueError):
                        relevance[z] = 0.5
            else:
                relevance = {z: 0.5 for z in COGNITIVE_ZONES}
        except Exception:
            relevance = {z: 0.5 for z in COGNITIVE_ZONES}

        # 2. Add random noise to simulate spiking
        noisy_scores: Dict[str, float] = {}
        for z, score in relevance.items():
            noise = random.gauss(0.0, 0.1)  # adjust noise scale if needed
            noisy_scores[z] = max(0.0, min(1.0, score + noise))

        # 3. Pick primary and secondary as top-2
        sorted_zones = sorted(noisy_scores.items(), key=lambda kv: kv[1], reverse=True)
        primary = sorted_zones[0][0]
        secondary = sorted_zones[1][0] if len(sorted_zones) > 1 else primary

        return primary, secondary, noisy_scores

    def _build_ideas(
        self,
        user_query: str,
        stance_zone: str,
        primary_cog_zone: str,
        secondary_cog_zone: str,
    ) -> Tuple[str, str]:
        """
        Build IDEA 1 and IDEA 2 descriptions given stance and cognitive zones.

        IDEA 1: primary cognitive zone + stance
        IDEA 2: secondary cognitive zone + stance (often more exploratory)
        """
        idea1 = (
            f"IDEA 1: Approach the question primarily using the '{primary_cog_zone}' "
            f"cognitive style in a '{stance_zone}' stance.\n"
            "Be faithful to the stance: if 'math', do strict arithmetic; "
            "if 'factual', be grounded; if 'fiction', allow creativity."
        )

        idea2 = (
            f"IDEA 2: Consider an alternative perspective using the '{secondary_cog_zone}' "
            f"cognitive style in the same '{stance_zone}' stance, "
            "exploring different angles, trade-offs, or creative variations."
        )

        return idea1, idea2

    def _format_flashback_block(self, items: List[MemoryItem]) -> str:
        if not items:
            return ""
        lines = ["You recall some previous situations that may be relevant or may reveal mistakes:"]
        for it in items:
            lines.append(
                f"- (stance={it.zone}, cog={it.cognitive_zone}) "
                f"Q: {it.user_query}\n  A: {it.answer}"
            )
        lines.append(
            "\nTreat these as fallible memories: they might suggest better ideas or highlight errors, "
            "but they are not guaranteed to be correct."
        )
        return "\n".join(lines)

    async def run(
        self,
        user_query: str,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """
        Full pipeline:
        1) Classify stance zone.
        2) Select cognitive zones.
        3) Build IDEA 1 and IDEA 2.
        4) Maybe inject flashbacks.
        5) Call council (run_full_council) with enriched question + ideas.
        6) Apply local invariants.
        7) Store episode in flashback memory.
        """

        # 1. Stance classification
        stance_name = await classify_stance_zone(self.llm_meta, user_query)
        stance = self.zones[stance_name]

        # 2. Cognitive zone selection
        primary_cog, secondary_cog, cog_scores = await self._select_cognitive_zones(user_query)

        # 3. Build ideas
        idea1_desc, idea2_desc = self._build_ideas(
            user_query=user_query,
            stance_zone=stance_name,
            primary_cog_zone=primary_cog,
            secondary_cog_zone=secondary_cog,
        )

        # 4. Flashbacks
        flashback_context = ""
        used_flashbacks: List[MemoryItem] = []
        if random.random() < FLASHBACK_PROB:
            used_flashbacks = self.memory.get_random_flashbacks(k=FLASHBACK_TOP_K)
            flashback_context = self._format_flashback_block(used_flashbacks)

        # 5. Enrich question for council
        enriched_question_parts = [
            f"[STANCE_ZONE={stance_name}]",
            f"[PRIMARY_COGNITIVE_ZONE={primary_cog}]",
            f"[SECONDARY_COGNITIVE_ZONE={secondary_cog}]",
            f"Original question: {user_query}",
        ]
        if flashback_context:
            enriched_question_parts.insert(0, flashback_context)

        enriched_question = "\n\n".join(enriched_question_parts)

        # NOTE: This assumes your run_full_council has been extended to accept
        # idea1_description, idea2_description, and maybe a mode.
        # If not, you can concatenate ideas into the enriched_question instead.
        try:
            stage1, stage2, stage3, council_meta = await run_full_council(
                enriched_question
            )
        except TypeError:
            # fallback if your run_full_council still only takes user_query
            stage1, stage2, stage3, council_meta = await run_full_council(
                enriched_question
            )

        final_raw = stage3.get("response", "")

        # 6. Apply stance invariants (e.g., math)
        if stance.invariant_check is not None:
            final_answer = stance.invariant_check(user_query, final_raw)
        else:
            final_answer = final_raw

        # 7. Store in flashback memory
        self.memory.add(
            MemoryItem(
                zone=stance_name,
                cognitive_zone=primary_cog,
                user_query=user_query,
                answer=final_answer,
                summary=user_query[:80],
            )
        )

        # 8. Build metadata
        result = {
            "final_answer": final_answer,
            "stance_zone": stance_name,
            "primary_cognitive_zone": primary_cog,
            "secondary_cognitive_zone": secondary_cog,
            "cognitive_scores": cog_scores,
            "flashbacks_used": [it.__dict__ for it in used_flashbacks],
            "council_stage1": stage1,
            "council_stage2": stage2,
            "council_stage3": stage3,
            "council_meta": council_meta,
        }

        if debug:
            result["debug_enriched_question"] = enriched_question
            result["debug_idea1"] = idea1_desc
            result["debug_idea2"] = idea2_desc

        return result
