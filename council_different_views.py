"""
council_different_views.py

3-stage LLM Council orchestration with:
- Optional IDEA 1 / IDEA 2 descriptions (two competing approaches).
- Random external "what-if" intervention.
- Local vector store (JSON + cosine similarity) used as a flashback/theoretical context.
- Double-graph reasoning: two full council runs with different biases (idea1_bias vs idea2_bias),
  followed by a combined chairman synthesis.

Main entrypoints:
    async def run_full_council(...)
    async def run_double_graph_council(...)

run_full_council:
    (stage1_results, stage2_results, stage3_result, metadata)

run_double_graph_council:
    (graph1_bundle, graph2_bundle, final_combined_dict)
"""

from __future__ import annotations

import json
import math
import os
import random
import uuid
import asyncio
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple, Optional

from .openrouter import query_models_parallel, query_model
from .config import COUNCIL_MODELS, CHAIRMAN_MODEL


# ---------------------------------------------------------------------------
# Local vector store (simple hash-based embeddings + cosine similarity)
# ---------------------------------------------------------------------------

VECTOR_DB_PATH = "council_memory.json"
EMBED_DIM = 256


def _hash_embed(text: str, dim: int = EMBED_DIM) -> List[float]:
    """
    Very simple deterministic embedding for local similarity.

    - Lowercase, split on whitespace.
    - For each token, hash(token) % dim and increment that dimension.

    This is just for demo; replace with real embeddings if you like.
    """
    vec = [0.0] * dim
    tokens = text.lower().split()
    for tok in tokens:
        idx = hash(tok) % dim
        vec[idx] += 1.0
    return vec


def _cosine(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


@dataclass
class CouncilMemoryItem:
    id: str
    user_query: str
    final_answer: str
    title: str
    meta_summary: str
    embedding: List[float]


class LocalVectorStore:
    def __init__(self, path: str = VECTOR_DB_PATH, dim: int = EMBED_DIM):
        self.path = path
        self.dim = dim
        self.items: List[CouncilMemoryItem] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            self.items = []
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.items = [
                CouncilMemoryItem(
                    id=it["id"],
                    user_query=it["user_query"],
                    final_answer=it["final_answer"],
                    title=it.get("title", ""),
                    meta_summary=it.get("meta_summary", ""),
                    embedding=it.get("embedding", []),
                )
                for it in raw
            ]
        except Exception:
            self.items = []

    def _save(self) -> None:
        try:
            data = [asdict(it) for it in self.items]
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            # best-effort, ignore
            pass

    def add_example(
        self,
        user_query: str,
        final_answer: str,
        title: str,
        meta_summary: str,
    ) -> CouncilMemoryItem:
        text_for_embed = user_query + "\n\n" + final_answer
        emb = _hash_embed(text_for_embed, dim=self.dim)
        item = CouncilMemoryItem(
            id=str(uuid.uuid4()),
            user_query=user_query,
            final_answer=final_answer,
            title=title,
            meta_summary=meta_summary,
            embedding=emb,
        )
        self.items.append(item)
        self._save()
        return item

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.2,
    ) -> List[CouncilMemoryItem]:
        if not self.items:
            return []
        q_emb = _hash_embed(query, dim=self.dim)

        scored = []
        for it in self.items:
            if not it.embedding:
                continue
            s = _cosine(q_emb, it.embedding)
            if s >= min_score:
                scored.append((s, it))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [it for s, it in scored[:k]]


# Global store instance
_VECTOR_STORE = LocalVectorStore()


# ---------------------------------------------------------------------------
# Mode helper
# ---------------------------------------------------------------------------

def _mode_instructions(mode: str) -> str:
    """
    Small helper to inject mode-specific bias into prompts.

    Examples:
    - "balanced": default behavior.
    - "idea1_bias": conservative / risk-averse, weight IDEA 1 more.
    - "idea2_bias": exploratory / creative, weight IDEA 2 more.
    """
    mode = mode.lower()
    if mode == "idea1_bias":
        return (
            "MODE: IDEA 1 BIAS / RISK-AVERSE.\n"
            "Prefer stable, conservative, well-justified solutions. "
            "If there is a trade-off between safety/stability and novelty, "
            "lean toward safety and stability. Give more weight to perspectives "
            "that align with IDEA 1 when reasonable.\n"
        )
    if mode == "idea2_bias":
        return (
            "MODE: IDEA 2 BIAS / EXPLORATORY.\n"
            "Prefer creative, exploratory, or unconventional solutions, "
            "as long as they remain coherent. If there is a trade-off between "
            "stability and innovation, lean toward innovation. Give more weight "
            "to perspectives that align with IDEA 2 when reasonable.\n"
        )
    if mode == "risk_averse":
        return (
            "MODE: RISK-AVERSE.\n"
            "Be cautious and conservative. Prioritize robustness, safety, and "
            "predictability over novelty.\n"
        )
    if mode == "exploratory":
        return (
            "MODE: EXPLORATORY.\n"
            "Be creative and willing to propose unconventional ideas, "
            "as long as they remain logically consistent.\n"
        )
    # default balanced
    return (
        "MODE: BALANCED.\n"
        "Weigh stability and innovation equally. Consider both IDEA 1 and IDEA 2 "
        "without strong bias.\n"
    )


# ---------------------------------------------------------------------------
# Stage 1: Collect individual responses
# ---------------------------------------------------------------------------

async def stage1_collect_responses(
    user_query: str,
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
    retrieved_memories: Optional[List[CouncilMemoryItem]] = None,
    mode: str = "balanced",
) -> List[Dict[str, Any]]:
    """
    Stage 1: Collect individual responses from all council models.

    Args:
        user_query: The user's question
        idea1_description: Optional high-level description of IDEA 1
        idea2_description: Optional high-level description of IDEA 2
        retrieved_memories: Optional flashbacks from vector store
        mode: reasoning mode (balanced, idea1_bias, idea2_bias, risk_averse, exploratory)

    Returns:
        List of dicts with 'model' and 'response' keys
    """
    memory_block = ""
    if retrieved_memories:
        lines = ["Some past council decisions that might be relevant:"]
        for it in retrieved_memories:
            lines.append(
                f"- Title: {it.title}\n  Q: {it.user_query}\n  Final answer: {it.final_answer}"
            )
        memory_block = (
            "\n".join(lines)
            + "\n\nUse them only as theoretical hints; they may contain errors."
        )

    ideas_block = ""
    if idea1_description or idea2_description:
        ideas_block_lines = [
            "We are considering two high-level approaches (IDEA 1 and IDEA 2):"
        ]
        if idea1_description:
            ideas_block_lines.append(f"- IDEA 1: {idea1_description}")
        if idea2_description:
            ideas_block_lines.append(f"- IDEA 2: {idea2_description}")
        ideas_block_lines.append(
            "You do not need to pick one now, but you can use them as perspectives."
        )
        ideas_block = "\n".join(ideas_block_lines)

    mode_block = _mode_instructions(mode)

    prompt_parts = [mode_block]
    if memory_block:
        prompt_parts.append(memory_block)
    if ideas_block:
        prompt_parts.append(ideas_block)

    prompt_parts.append(f"User question:\n{user_query}")
    prompt_parts.append(
        "Please provide your best, standalone answer in this mode. "
        "Be explicit about reasoning and assumptions, but do not reference other models."
    )

    full_prompt = "\n\n".join(prompt_parts)
    messages = [{"role": "user", "content": full_prompt}]

    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    stage1_results: List[Dict[str, Any]] = []
    for model, response in responses.items():
        if response is not None:
            stage1_results.append(
                {
                    "model": model,
                    "response": response.get("content", ""),
                }
            )

    return stage1_results


# ---------------------------------------------------------------------------
# Stage 2: Rankings
# ---------------------------------------------------------------------------

def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """
    Parse the FINAL RANKING section from the model's response.

    Args:
        ranking_text: The full text response from the model

    Returns:
        List of response labels in ranked order (e.g. ["Response C", "Response A", ...])
    """
    import re

    if "FINAL RANKING:" in ranking_text:
        parts = ranking_text.split("FINAL RANKING:")
        if len(parts) >= 2:
            ranking_section = parts[1]
            numbered_matches = re.findall(r"\d+\.\s*Response [A-Z]", ranking_section)
            if numbered_matches:
                return [
                    re.search(r"Response [A-Z]", m).group()  # type: ignore
                    for m in numbered_matches
                ]
            matches = re.findall(r"Response [A-Z]", ranking_section)
            return matches

    import re as _re
    matches = _re.findall(r"Response [A-Z]", ranking_text)
    return matches


def calculate_aggregate_rankings(
    stage2_results: List[Dict[str, Any]],
    label_to_model: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Calculate aggregate rankings across all models.

    Args:
        stage2_results: Rankings from each model
        label_to_model: Mapping from anonymous labels to model names

    Returns:
        List of dicts with model name and average rank, sorted best to worst
    """
    from collections import defaultdict

    model_positions = defaultdict(list)

    for ranking in stage2_results:
        ranking_text = ranking["ranking"]
        parsed_ranking = parse_ranking_from_text(ranking_text)

        for position, label in enumerate(parsed_ranking, start=1):
            if label in label_to_model:
                model_name = label_to_model[label]
                model_positions[model_name].append(position)

    aggregate: List[Dict[str, Any]] = []
    for model, positions in model_positions.items():
        if positions:
            avg_rank = sum(positions) / len(positions)
            aggregate.append(
                {
                    "model": model,
                    "average_rank": round(avg_rank, 2),
                    "rankings_count": len(positions),
                }
            )

    aggregate.sort(key=lambda x: x["average_rank"])
    return aggregate


async def stage2_collect_rankings(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
    mode: str = "balanced",
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Stage 2: Each model ranks the anonymized responses.

    Args:
        user_query: The original user query
        stage1_results: Results from Stage 1
        idea1_description: Optional IDEA 1 description
        idea2_description: Optional IDEA 2 description
        mode: reasoning mode

    Returns:
        Tuple of (rankings list, label_to_model mapping)
    """
    labels = [chr(65 + i) for i in range(len(stage1_results))]
    label_to_model = {
        f"Response {label}": result["model"]
        for label, result in zip(labels, stage1_results)
    }

    responses_text = "\n\n".join(
        [
            f"Response {label}:\n{result['response']}"
            for label, result in zip(labels, stage1_results)
        ]
    )

    ideas_block = ""
    if idea1_description or idea2_description:
        lines = ["Two high-level approaches are under consideration:"]
        if idea1_description:
            lines.append(f"- IDEA 1: {idea1_description}")
        if idea2_description:
            lines.append(f"- IDEA 2: {idea2_description}")
        lines.append(
            "You may consider which responses align better with each idea, "
            "but your final ranking should reflect overall quality."
        )
        ideas_block = "\n".join(lines)

    mode_block = _mode_instructions(mode)

    ranking_prompt = f"""{mode_block}
You are evaluating different responses to the following question:

Question: {user_query}

{ideas_block}

Here are the responses from different models (anonymized):

{responses_text}

Your task:
1. First, evaluate each response individually. For each response, explain what it does well and what it does poorly.
2. Then, at the very end of your response, provide a final ranking.

IMPORTANT: Your final ranking MUST be formatted EXACTLY as follows:
- Start with the line "FINAL RANKING:" (all caps, with colon)
- Then list the responses from best to worst as a numbered list
- Each line should be: number, period, space, then ONLY the response label (e.g., "1. Response A")
- Do not add any other text or explanations in the ranking section
"""

    messages = [{"role": "user", "content": ranking_prompt}]
    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    stage2_results: List[Dict[str, Any]] = []
    for model, response in responses.items():
        if response is not None:
            full_text = response.get("content", "")
            parsed = parse_ranking_from_text(full_text)
            stage2_results.append(
                {
                    "model": model,
                    "ranking": full_text,
                    "parsed_ranking": parsed,
                }
            )

    return stage2_results, label_to_model


# ---------------------------------------------------------------------------
# Stage 3: Chairman synthesis
# ---------------------------------------------------------------------------

async def stage3_synthesize_final(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    stage2_results: List[Dict[str, Any]],
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
    retrieved_memories: Optional[List[CouncilMemoryItem]] = None,
    mode: str = "balanced",
) -> Dict[str, Any]:
    """
    Stage 3: Chairman synthesizes final response.

    Args:
        user_query: The original user query
        stage1_results: Individual model responses from Stage 1
        stage2_results: Rankings from Stage 2
        idea1_description: Optional IDEA 1 description
        idea2_description: Optional IDEA 2 description
        retrieved_memories: optional flashback memory items
        mode: reasoning mode

    Returns:
        Dict with 'model' and 'response' keys
    """
    stage1_text = "\n\n".join(
        [
            f"Model: {result['model']}\nResponse: {result['response']}"
            for result in stage1_results
        ]
    )

    stage2_text = "\n\n".join(
        [
            f"Model: {result['model']}\nRanking: {result['ranking']}"
            for result in stage2_results
        ]
    )

    memory_block = ""
    if retrieved_memories:
        lines = [
            "PAST COUNCIL EPISODES (for context; these may contain errors and should not override current reasoning):"
        ]
        for it in retrieved_memories:
            lines.append(
                f"- Title: {it.title}\n  Q: {it.user_query}\n  Final answer: {it.final_answer}\n  Summary: {it.meta_summary}"
            )
        memory_block = "\n".join(lines) + "\n\n"

    ideas_block = ""
    if idea1_description or idea2_description:
        lines = ["Two high-level approaches are under consideration:"]
        if idea1_description:
            lines.append(f"- IDEA 1: {idea1_description}")
        if idea2_description:
            lines.append(f"- IDEA 2: {idea2_description}")
        ideas_block = "\n".join(lines) + "\n\n"

    mode_block = _mode_instructions(mode)

    chairman_prompt = f"""{mode_block}
{memory_block}{ideas_block}You are the Chairman of an LLM Council. Multiple AI models have provided responses to a user's question, and then ranked each other's responses.

Original Question: {user_query}

STAGE 1 - Individual Responses:
{stage1_text}

STAGE 2 - Peer Rankings:
{stage2_text}

Your task as Chairman is to synthesize all of this information into a single, comprehensive, accurate answer to the user's original question. Consider:
- The individual responses and their insights
- The peer rankings and what they reveal about response quality
- Any patterns of agreement or disagreement
- The two high-level ideas (if any) and how they may be combined or adjudicated
- The mode specification above (e.g., risk-averse vs exploratory)

Provide a clear, well-reasoned final answer that represents the council's collective wisdom:
"""

    messages = [{"role": "user", "content": chairman_prompt}]
    response = await query_model(CHAIRMAN_MODEL, messages)

    if response is None:
        return {
            "model": CHAIRMAN_MODEL,
            "response": "Error: Unable to generate final synthesis.",
        }

    return {
        "model": CHAIRMAN_MODEL,
        "response": response.get("content", ""),
    }


# ---------------------------------------------------------------------------
# Conversation title
# ---------------------------------------------------------------------------

async def generate_conversation_title(user_query: str) -> str:
    """
    Generate a short title for a conversation based on the first user message.

    Uses a cheap/fast model (you can change the model name here).
    """
    title_model = "google/gemini-2.5-flash"

    title_prompt = f"""Generate a very short title (3-5 words maximum) that summarizes the following question.
The title should be concise and descriptive. Do not use quotes or punctuation in the title.

Question: {user_query}

Title:"""

    messages = [{"role": "user", "content": title_prompt}]
    response = await query_model(title_model, messages, timeout=30.0)

    if response is None:
        return "New Conversation"

    title = response.get("content", "New Conversation").strip()
    title = title.strip("\"'")
    if len(title) > 50:
        title = title[:47] + "..."
    return title


# ---------------------------------------------------------------------------
# Random "what-if" intervention
# ---------------------------------------------------------------------------

async def maybe_random_what_if(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    probability: float = 0.25,
) -> Optional[Dict[str, Any]]:
    """
    With some probability, call an extra model to propose a 'what-if' idea
    based on the original question and Stage 1 responses.
    """
    if random.random() > probability:
        return None

    what_if_model = CHAIRMAN_MODEL

    summaries = "\n\n".join(
        [f"Model {r['model']} said:\n{r['response']}" for r in stage1_results]
    )
    prompt = f"""You are an outside challenger to an LLM council.

The council is discussing the question:
{user_query}

So far, they have said:
{summaries}

Your job:
- Propose a single new 'what-if' or alternative idea that the council might be missing.
- It should be concise, high-level, and potentially destabilize their current thinking.
- Do NOT answer the original question fully; just propose the what-if.

Respond with 1-3 sentences at most.
"""

    messages = [{"role": "user", "content": prompt}]
    resp = await query_model(what_if_model, messages)
    if resp is None:
        return None

    return {
        "model": what_if_model,
        "what_if": resp.get("content", ""),
    }


# ---------------------------------------------------------------------------
# Full single-graph pipeline
# ---------------------------------------------------------------------------

async def run_full_council(
    user_query: str,
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
    mode: str = "balanced",
) -> Tuple[List, List, Dict, Dict]:
    """
    Run the complete 3-stage council process, with optional IDEA 1 / IDEA 2 context
    and vector-store flashback integration.

    Args:
        user_query: The user's question
        idea1_description: Optional description of IDEA 1
        idea2_description: Optional description of IDEA 2
        mode: reasoning mode ("balanced", "idea1_bias", "idea2_bias", etc.)

    Returns:
        (stage1_results, stage2_results, stage3_result, metadata)
    """
    # 0. Retrieve similar past episodes
    retrieved_memories = _VECTOR_STORE.similarity_search(
        user_query, k=3, min_score=0.25
    )

    # Stage 1
    stage1_results = await stage1_collect_responses(
        user_query=user_query,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        retrieved_memories=retrieved_memories,
        mode=mode,
    )

    if not stage1_results:
        return [], [], {
            "model": "error",
            "response": "All models failed to respond. Please try again.",
        }, {}

    # Optional: random what-if
    what_if_info = await maybe_random_what_if(user_query, stage1_results)

    # Stage 2
    stage2_results, label_to_model = await stage2_collect_rankings(
        user_query=user_query,
        stage1_results=stage1_results,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        mode=mode,
    )

    aggregate_rankings = calculate_aggregate_rankings(stage2_results, label_to_model)

    # Stage 3
    stage3_result = await stage3_synthesize_final(
        user_query=user_query,
        stage1_results=stage1_results,
        stage2_results=stage2_results,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        retrieved_memories=retrieved_memories,
        mode=mode,
    )

    final_answer_text = stage3_result.get("response", "")

    # Title + meta-summary
    try:
        title = await generate_conversation_title(user_query)
    except Exception:
        title = "Council Session"

    meta_summary = (
        f"Mode={mode}; top model(s)="
        f"{', '.join([m['model'] for m in aggregate_rankings[:2]])}"
    )

    stored_item = _VECTOR_STORE.add_example(
        user_query=user_query,
        final_answer=final_answer_text,
        title=title,
        meta_summary=meta_summary,
    )

    metadata: Dict[str, Any] = {
        "label_to_model": label_to_model,
        "aggregate_rankings": aggregate_rankings,
        "retrieved_memories": [asdict(it) for it in retrieved_memories],
        "stored_item_id": stored_item.id,
        "what_if": what_if_info,
        "mode": mode,
    }

    return stage1_results, stage2_results, stage3_result, metadata


# ---------------------------------------------------------------------------
# Double-graph reasoning: two biased councils + combined synthesis
# ---------------------------------------------------------------------------

def _disagreement_score(aggregate_rankings: List[Dict[str, Any]]) -> float:
    """
    Compute a simple disagreement / spread metric from aggregate rankings.
    Larger value means more spread across models.

    We just take the standard deviation of average_rank.
    """
    if not aggregate_rankings:
        return 0.0
    vals = [r["average_rank"] for r in aggregate_rankings]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return math.sqrt(var)


async def run_double_graph_council(
    user_query: str,
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Run TWO council graphs in parallel with different biases, then synthesize:

    - Graph 1: mode="idea1_bias" (risk-averse / conservative, leaning IDEA 1).
    - Graph 2: mode="idea2_bias" (exploratory / creative, leaning IDEA 2).

    Returns:
        graph1_bundle: {
            "stage1": ...,
            "stage2": ...,
            "stage3": ...,
            "meta": ...,
        }
        graph2_bundle: same for graph 2
        final_combined: {
            "model": CHAIRMAN_MODEL,
            "response": combined_answer,
            "meta": { ...summary of both graphs... }
        }
    """
    # Run both councils concurrently
    modes = ["idea1_bias", "idea2_bias"]
    (s1_g1, s2_g1, s3_g1, meta_g1), (s1_g2, s2_g2, s3_g2, meta_g2) = await asyncio.gather(
        run_full_council(
            user_query,
            idea1_description=idea1_description,
            idea2_description=idea2_description,
            mode=modes[0],
        ),
        run_full_council(
            user_query,
            idea1_description=idea1_description,
            idea2_description=idea2_description,
            mode=modes[1],
        ),
    )

    graph1_bundle = {
        "stage1": s1_g1,
        "stage2": s2_g1,
        "stage3": s3_g1,
        "meta": meta_g1,
    }
    graph2_bundle = {
        "stage1": s1_g2,
        "stage2": s2_g2,
        "stage3": s3_g2,
        "meta": meta_g2,
    }

    # Compute simple disagreement scores
    disag1 = _disagreement_score(meta_g1.get("aggregate_rankings", []))
    disag2 = _disagreement_score(meta_g2.get("aggregate_rankings", []))

    # Build combined synthesis prompt
    g1_answer = s3_g1.get("response", "")
    g2_answer = s3_g2.get("response", "")

    prompt = f"""
You are the SUPER-CHAIRMAN overseeing TWO independent councils (Graph 1 and Graph 2)
that analyzed the SAME user question with different biases.

User Question:
{user_query}

IDEA 1 (if provided):
{idea1_description or "(none provided)"}

IDEA 2 (if provided):
{idea2_description or "(none provided)"}

GRAPH 1 (mode=idea1_bias / risk-averse):
- Final answer:
{g1_answer}

- Aggregate rankings summary (JSON):
{json.dumps(meta_g1.get("aggregate_rankings", []), indent=2)}

- Disagreement score (higher means more spread): {disag1:.3f}

GRAPH 2 (mode=idea2_bias / exploratory):
- Final answer:
{g2_answer}

- Aggregate rankings summary (JSON):
{json.dumps(meta_g2.get("aggregate_rankings", []), indent=2)}

- Disagreement score (higher means more spread): {disag2:.3f}

Your tasks:
1. Briefly compare the two final answers: where do they agree, where do they differ?
2. Interpret the disagreement scores and ranking patterns: which graph seems more internally consistent or 'tight', and which is more diverse or uncertain?
3. Produce a SINGLE, final, well-reasoned answer to the user's question that:
   - Leans more on Graph 1 when safety/conservatism is clearly more appropriate.
   - Leans more on Graph 2 when exploration/innovation is clearly more appropriate.
   - If both graphs are strong and compatible, integrate their insights.
4. Explicitly mention in 1-2 sentences how you weighted Graph 1 vs Graph 2 in your decision.

Now provide your final answer (you may structure it in sections if useful):
"""

    messages = [{"role": "user", "content": prompt}]
    combined_resp = await query_model(CHAIRMAN_MODEL, messages)

    if combined_resp is None:
        final_combined = {
            "model": CHAIRMAN_MODEL,
            "response": (
                "Error: unable to generate combined synthesis from the two graphs. "
                "Falling back to Graph 1's final answer:\n\n" + g1_answer
            ),
            "meta": {
                "used_fallback": True,
                "graph1_disagreement": disag1,
                "graph2_disagreement": disag2,
            },
        }
    else:
        final_text = combined_resp.get("content", "")
        final_combined = {
            "model": CHAIRMAN_MODEL,
            "response": final_text,
            "meta": {
                "used_fallback": False,
                "graph1_disagreement": disag1,
                "graph2_disagreement": disag2,
            },
        }

    return graph1_bundle, graph2_bundle, final_combined
