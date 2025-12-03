"""
council_different_views.py

3-stage LLM Council orchestration with:
- Optional IDEA 1 / IDEA 2 descriptions (two competing approaches).
- Random external "what-if" intervention.
- Local ChromaDB vector store used as a flashback/theoretical context.
- Plugin-based invariants (math + coverage + length by default) on Stage 1 answers:
  * Each answer gets a consistency score.
  * Obviously bad answers are pruned before Stage 2/3.
- Flashback-induced doubt:
  * If many branches are killed by invariants AND we have flashbacks,
    we trigger a second pass in exploratory mode with a meta-doubt note.
- Double-graph reasoning: two full council runs with different biases
  (idea1_bias vs idea2_bias), followed by a combined chairman synthesis.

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

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from .openrouter import query_models_parallel, query_model
from .config import COUNCIL_MODELS, CHAIRMAN_MODEL
from .invariants import run_invariants, InvariantReport


# ---------------------------------------------------------------------------
# Local ChromaDB setup
# ---------------------------------------------------------------------------

CHROMA_PATH = os.getenv("COUNCIL_CHROMA_PATH", "council_chroma")
CHROMA_COLLECTION_NAME = os.getenv("COUNCIL_CHROMA_COLLECTION", "council_memory")
EMBED_MODEL_NAME = os.getenv("COUNCIL_EMBED_MODEL", "text-embedding-3-small")

_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_collection = None


def _get_chroma_collection():
    """
    Lazily initialize and return the Chroma collection used for council memory.

    Uses OpenAI embeddings by default. You can swap the embedding function if you like.
    """
    global _chroma_client, _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection

    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    embedding_function = OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=EMBED_MODEL_NAME,
    )

    _chroma_collection = _chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        embedding_function=embedding_function,
    )
    return _chroma_collection


@dataclass
class CouncilMemoryItem:
    id: str
    user_query: str
    final_answer: str
    title: str
    meta_summary: str
    score: float  # similarity score in [0,1] (approx)


def _add_memory_example(
    user_query: str,
    final_answer: str,
    title: str,
    meta_summary: str,
) -> CouncilMemoryItem:
    """
    Store a council episode in ChromaDB as a document + metadata.
    """
    coll = _get_chroma_collection()
    mem_id = str(uuid.uuid4())

    document = user_query + "\n\n" + final_answer
    metadata = {
        "user_query": user_query,
        "final_answer": final_answer,
        "title": title,
        "meta_summary": meta_summary,
    }

    coll.add(
        ids=[mem_id],
        documents=[document],
        metadatas=[metadata],
    )

    # Score is not known at insert time; use 1.0 (max) as a placeholder.
    return CouncilMemoryItem(
        id=mem_id,
        user_query=user_query,
        final_answer=final_answer,
        title=title,
        meta_summary=meta_summary,
        score=1.0,
    )


def _search_memories(
    query: str,
    k: int = 5,
    min_score: float = 0.2,
) -> List[CouncilMemoryItem]:
    """
    Retrieve similar past episodes from ChromaDB using the query text.

    Assumes cosine distance; converts to similarity via (1 - distance).
    Filters by min_score.
    """
    coll = _get_chroma_collection()

    res = coll.query(
        query_texts=[query],
        n_results=k,
        include=["metadatas", "documents", "distances"],
    )
    ids_list = res.get("ids", [[]])[0]
    metas_list = res.get("metadatas", [[]])[0]
    distances_list = res.get("distances", [[]])[0]

    items: List[CouncilMemoryItem] = []
    for mem_id, meta, dist in zip(ids_list, metas_list, distances_list):
        # For cosine distance in [0,2], similarity ~ 1 - dist/2. For typical configs
        # often [0,1]. We keep it simple: sim = 1 - dist.
        sim = 1.0 - float(dist)
        if sim < min_score:
            continue
        items.append(
            CouncilMemoryItem(
                id=str(mem_id),
                user_query=meta.get("user_query", ""),
                final_answer=meta.get("final_answer", ""),
                title=meta.get("title", ""),
                meta_summary=meta.get("meta_summary", ""),
                score=sim,
            )
        )

    # Already returned in descending similarity, but sort just in case.
    items.sort(key=lambda it: it.score, reverse=True)
    return items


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
    meta_doubt_note: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 1: Collect individual responses from all council models.

    meta_doubt_note:
        Optional meta-critique text injected if this is a second pass
        triggered by flashback-induced doubt.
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

    doubt_block = ""
    if meta_doubt_note:
        doubt_block = (
            "META DOUBT NOTE:\n"
            "The previous reasoning pass showed local inconsistencies. "
            "Use the following meta-critique as a hint to explore alternative paths:\n"
            f"{meta_doubt_note}\n"
        )

    mode_block = _mode_instructions(mode)

    prompt_parts = [mode_block]
    if doubt_block:
        prompt_parts.append(doubt_block)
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
# Invariants scoring for Stage 1 (generic, plugin-based)
# ---------------------------------------------------------------------------

def _score_stage1_invariants(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Run the generic invariant engine on each Stage 1 answer.

    - Adds to each entry:
        r["invariant_ok"]        : bool
        r["invariant_score"]     : float in [0,1]
        r["invariant_violations"]: list of {name, message, severity}
    - Returns:
        (annotated_results, bad_ratio) where bad_ratio is the fraction of
        answers with invariant_ok == False.
    """
    if not stage1_results:
        return stage1_results, 0.0

    bad = 0
    total = len(stage1_results)

    for r in stage1_results:
        ans = r.get("response", "")
        report: InvariantReport = run_invariants(user_query, ans)
        r["invariant_ok"] = report.ok
        r["invariant_score"] = report.score
        r["invariant_violations"] = [
            {"name": v.name, "message": v.message, "severity": v.severity}
            for v in report.violations
        ]
        if not report.ok:
            bad += 1

    bad_ratio = bad / total if total > 0 else 0.0
    return stage1_results, bad_ratio


# ---------------------------------------------------------------------------
# Stage 2: Rankings
# ---------------------------------------------------------------------------

def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """
    Parse the FINAL RANKING section from the model's response.

    Returns list of response labels in ranked order.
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
    meta_doubt_note: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Stage 2: Each model ranks the anonymized responses.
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

    doubt_block = ""
    if meta_doubt_note:
        doubt_block = (
            "META DOUBT NOTE:\n"
            "A previous reasoning pass showed local inconsistencies. "
            "Use the following meta-critique to sharpen your evaluation:\n"
            f"{meta_doubt_note}\n\n"
        )

    mode_block = _mode_instructions(mode)

    ranking_prompt = f"""{mode_block}
{doubt_block}You are evaluating different responses to the following question:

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
    meta_doubt_note: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Stage 3: Chairman synthesizes final response.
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

    doubt_block = ""
    if meta_doubt_note:
        doubt_block = (
            "META DOUBT NOTE:\n"
            "The current council run was triggered after detecting local inconsistencies "
            "in a previous pass. Use the following meta-critique to refine your synthesis:\n"
            f"{meta_doubt_note}\n\n"
        )

    mode_block = _mode_instructions(mode)

    chairman_prompt = f"""{mode_block}
{doubt_block}{memory_block}{ideas_block}You are the Chairman of an LLM Council. Multiple AI models have provided responses to a user's question, and then ranked each other's responses.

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
- The meta-doubt note (if present), which indicates where earlier reasoning may have gone wrong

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
# Internal: run a single council pass (no doubt logic here)
# ---------------------------------------------------------------------------

async def _run_council_pass(
    user_query: str,
    idea1_description: Optional[str],
    idea2_description: Optional[str],
    mode: str,
    retrieved_memories: List[CouncilMemoryItem],
    meta_doubt_note: Optional[str],
    store_result: bool,
) -> Tuple[List, List, Dict, Dict]:
    """
    Internal helper: run a single 3-stage council pipeline with:
    - given mode
    - fixed retrieved_memories
    - optional meta_doubt_note
    - optional storage into ChromaDB
    """
    # Stage 1
    stage1_results_raw = await stage1_collect_responses(
        user_query=user_query,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        retrieved_memories=retrieved_memories,
        mode=mode,
        meta_doubt_note=meta_doubt_note,
    )

    if not stage1_results_raw:
        return [], [], {
            "model": "error",
            "response": "All models failed to respond. Please try again.",
        }, {}

    # Invariant scoring
    stage1_annotated, bad_ratio = _score_stage1_invariants(
        user_query, stage1_results_raw
    )

    # Prune obviously bad answers, but never drop *all* branches
    live_stage1 = [r for r in stage1_annotated if r.get("invariant_ok", True)]
    if not live_stage1:
        live_stage1 = stage1_annotated

    # Optional: random what-if, based on pruned answers
    what_if_info = await maybe_random_what_if(user_query, live_stage1)

    # Stage 2
    stage2_results, label_to_model = await stage2_collect_rankings(
        user_query=user_query,
        stage1_results=live_stage1,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        mode=mode,
        meta_doubt_note=meta_doubt_note,
    )

    aggregate_rankings = calculate_aggregate_rankings(stage2_results, label_to_model)

    # Stage 3
    stage3_result = await stage3_synthesize_final(
        user_query=user_query,
        stage1_results=live_stage1,
        stage2_results=stage2_results,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        retrieved_memories=retrieved_memories,
        mode=mode,
        meta_doubt_note=meta_doubt_note,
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

    stored_item_id = None
    if store_result:
        stored_item = _add_memory_example(
            user_query=user_query,
            final_answer=final_answer_text,
            title=title,
            meta_summary=meta_summary,
        )
        stored_item_id = stored_item.id

    metadata: Dict[str, Any] = {
        "label_to_model": label_to_model,
        "aggregate_rankings": aggregate_rankings,
        "retrieved_memories": [asdict(it) for it in retrieved_memories],
        "stored_item_id": stored_item_id,
        "what_if": what_if_info,
        "mode": mode,
        "invariants": {
            "bad_ratio": bad_ratio,
            "total_answers": len(stage1_results_raw),
            "pruned_answers": len(stage1_results_raw) - len(live_stage1),
        },
        # raw stage1, including invariant annotations
        "stage1_raw": stage1_results_raw,
        "meta_doubt_note": meta_doubt_note,
    }

    return live_stage1, stage2_results, stage3_result, metadata


# ---------------------------------------------------------------------------
# Full single-graph pipeline with flashback-induced doubt
# ---------------------------------------------------------------------------

async def run_full_council(
    user_query: str,
    idea1_description: Optional[str] = None,
    idea2_description: Optional[str] = None,
    mode: str = "balanced",
) -> Tuple[List, List, Dict, Dict]:
    """
    Run the complete 3-stage council process with:
    - ChromaDB flashbacks
    - Plugin-based invariants
    - Flashback-induced doubt (second pass in exploratory mode when needed)

    Behavior:
    1. Retrieve flashbacks from Chroma using user_query.
    2. Run a first pass with the requested mode.
    3. If many branches fail invariants AND flashbacks exist, build a meta-doubt note
       and run a second pass in mode='exploratory'.
    4. Store only the final pass in Chroma (by default).
    5. Return the final pass as the main result, with the first pass stored in metadata.
    """
    # 0. Retrieve similar past episodes
    retrieved_memories = _search_memories(user_query, k=3, min_score=0.25)
    flashbacks_present = bool(retrieved_memories)

    # 1. First pass (no doubt note, do NOT store yet)
    s1_first, s2_first, s3_first, meta_first = await _run_council_pass(
        user_query=user_query,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        mode=mode,
        retrieved_memories=retrieved_memories,
        meta_doubt_note=None,
        store_result=False,
    )

    # If first pass fails entirely, just return that
    if meta_first.get("label_to_model") is None and s3_first.get("model") == "error":
        return s1_first, s2_first, s3_first, {
            **meta_first,
            "doubt": {"used": False, "reason": "first_pass_error"},
        }

    inv_meta = meta_first.get("invariants", {}) or {}
    bad_ratio = inv_meta.get("bad_ratio", 0.0)

    # Heuristic: trigger doubt if >= 50% of branches failed invariants
    use_doubt = (bad_ratio >= 0.5) and flashbacks_present

    if not use_doubt:
        # Store first pass final answer and return it
        final_text = s3_first.get("response", "")

        try:
            title = await generate_conversation_title(user_query)
        except Exception:
            title = "Council Session"

        meta_summary = (
            f"Mode={mode}; top model(s)="
            f"{', '.join([m['model'] for m in meta_first.get('aggregate_rankings', [])[:2]])}"
        )

        stored_item = _add_memory_example(
            user_query=user_query,
            final_answer=final_text,
            title=title,
            meta_summary=meta_summary,
        )

        meta_final = {
            **meta_first,
            "stored_item_id": stored_item.id,
            "doubt": {
                "used": False,
                "reason": "invariants_ok_or_no_flashbacks",
            },
            "first_pass": None,  # no second pass, so first == final
        }

        return s1_first, s2_first, s3_first, meta_final

    # 2. Build meta-doubt note summarizing first pass issues
    lines: List[str] = []
    lines.append(
        f"In the previous council pass, about {bad_ratio:.2f} of the branches "
        "failed local consistency invariants (math, coverage, length)."
    )

    # Sample a few violations from stage1_raw
    raw_stage = meta_first.get("stage1_raw", []) or []
    sample_violations = []
    for r in raw_stage:
        invs = r.get("invariant_violations", []) or []
        for v in invs:
            sample_violations.append(
                f"Model {r.get('model')} violated {v.get('name')}: {v.get('message')}"
            )
        if len(sample_violations) >= 5:
            break

    if sample_violations:
        lines.append("Examples of detected inconsistencies:")
        for v in sample_violations[:5]:
            lines.append(f"- {v}")

    if retrieved_memories:
        lines.append(
            "There are also relevant past council episodes that may suggest alternative patterns or solutions."
        )

    meta_doubt_note = "\n".join(lines)

    # 3. Second pass in exploratory mode, using the same flashbacks
    s1_second, s2_second, s3_second, meta_second = await _run_council_pass(
        user_query=user_query,
        idea1_description=idea1_description,
        idea2_description=idea2_description,
        mode="exploratory",
        retrieved_memories=retrieved_memories,
        meta_doubt_note=meta_doubt_note,
        store_result=True,  # store the final pass
    )

    # Merge metadata: second pass is main, but keep first pass context
    meta_final = {
        **meta_second,
        "doubt": {
            "used": True,
            "reason": "high_bad_ratio_and_flashbacks",
            "bad_ratio_first_pass": bad_ratio,
        },
        "first_pass": {
            "stage1": s1_first,
            "stage2": s2_first,
            "stage3": s3_first,
            "meta": meta_first,
        },
    }

    return s1_second, s2_second, s3_second, meta_final


# ---------------------------------------------------------------------------
# Double-graph reasoning: two biased councils + combined synthesis
# ---------------------------------------------------------------------------

def _disagreement_score(aggregate_rankings: List[Dict[str, Any]]) -> float:
    """
    Compute a simple disagreement / spread metric from aggregate rankings.
    Larger value means more spread across models.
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

    Each graph internally:
    - Retrieves flashbacks from Chroma.
    - Runs invariants and possibly triggers flashback-induced doubt reruns.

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

    disag1 = _disagreement_score(meta_g1.get("aggregate_rankings", []))
    disag2 = _disagreement_score(meta_g2.get("aggregate_rankings", []))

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
