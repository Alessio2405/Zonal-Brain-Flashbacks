# Zonal-Brain-Flashbacks 🧠✨

**Zonal-Brain-Flashbacks** is an experimental orchestration layer that wraps around existing LLMs and attempts to behave more like a *brain*: it reasons through multiple cognitive zones, uses multi-model councils, maintains episodic flashbacks using a vector store, and applies local invariants to prune weak reasoning branches.

This framework does **not** provide a model; it provides a "brain wrapper" and orchestration architecture for running complex, multi-perspective reasoning using any LLM backend.

---

## 🚀 Key Capabilities

### 🧠 Multiple Cognitive Zones

Each query is evaluated across a configurable set of cognitive zones (e.g., `analysis`, `creative`, `planning`, etc.). The system:

1. Scores zone relevance using an LLM classifier.
2. Adds noise to introduce brain-like variability.
3. Selects the **primary** and **secondary** zones.
4. Generates two complementary approaches:

   * **IDEA 1**: structured reasoning from the primary zone
   * **IDEA 2**: an alternative, more exploratory perspective

These IDEA descriptions are injected into the council to shape how the LLMs reason.

---

## 🧩 High-Level Architecture

The system is built from two major layers:

### 1. Council Layer (`council_different_views.py`)

A 3‑stage multi-model reasoning pipeline:

#### **Stage 1 — Individual Responses**

* Each model receives the enriched query (+ ideas + flashbacks).
* Responses are evaluated using **invariants** (plugin-style):

  * *MathInvariant*: detects arithmetic mistakes
  * *CoverageInvariant*: checks if the answer covers key query terms
  * *LengthInvariant*: prevents undersized responses
* Low-quality branches may be pruned.

#### **Stage 2 — Peer Ranking**

* Answers are anonymized.
* Models rank and critique each other’s responses.
* Rankings are aggregated.

#### **Stage 3 — Chairman Synthesis**

A chairman model receives:

* Stage 1 answers
* Stage 2 rankings
* FLASHBACKS (retrieved via ChromaDB)
* IDEA 1 and IDEA 2 descriptions
* The current mode (balanced / risk-averse / exploratory / idea-biased)

…and synthesizes the **final answer**.

### ✨ Flashbacks (ChromaDB)

The system stores episodic memories containing:

* User query
* Final answer
* Short title
* Meta-summary

At inference time it performs similarity search (via embeddings) and provides retrieved episodes as reasoning hints.

### 🔁 Meta-Doubt & Exploratory Re-Runs

If over half the Stage 1 answers violate invariants **and** flashbacks exist:

* The system triggers *meta-doubt*.
* It re-runs the entire council in **exploratory mode**, injecting a meta-doubt note summarizing issues.

The exploratory second pass becomes the final answer.

---

## 🧠 Zonal Brain Wrapper (`brain_zonal_council.py`)

This is the high-level class you use.

Processing pipeline:

1. **Stance Classification**
2. **Cognitive Zone Selection + Noise Spiking**
3. **IDEA 1 / IDEA 2 Generation**
4. **Local Flashback Retrieval**
5. **Full Council Execution**
6. **Stance-Specific Final Invariant Checks**
7. **Memory Storage** (local flashbacks)

Usage typically looks like:

```python
brain = BrainZonalCouncil()
result = await brain.run("Your question here", debug=True)
```

---

## 📦 Installation

```bash
git clone https://github.com/Alessio2405/Zonal-Brain-Flashbacks.git
cd Zonal-Brain-Flashbacks

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Required components:

* `chromadb` for episodic memory
* `openai` or your custom LLM backend for embeddings & models
* API keys for your LLM provider

Be sure to export:

```bash
export OPENAI_API_KEY="sk-..."
```

---

## 🖥️ CLI Demo

```bash
python demo_cli.py "Design a scalable LLM API gateway"
```

Interactive mode:

```bash
python demo_cli.py
```

You will see:

* Final answer
* Stance zone + cognitive zones
* Flashback / meta-doubt activity
* IDEA 1 / IDEA 2 (when debug enabled)

---

## 📘 Programmatic Example

```python
import asyncio
from brain_zonal_council import BrainZonalCouncil

async def main():
    brain = BrainZonalCouncil()
    output = await brain.run(
        "Design a scalable LLM API gateway that routes to multiple providers.",
        debug=True,
    )

    print(output["final_answer"])

asyncio.run(main())
```

---


---

## 🧭 Roadmap

* Add LLM-based invariants (contradiction, hallucination checks)
* Make zones + stances configurable via JSON/YAML
* Persist long-term memories
* Richer spiking dynamics
* Add more LLM backends
* Write a technical report / paper

---

## ⚠️ Disclaimer

This project is experimental and designed for research on brain-like orchestration and multi-agent reasoning. It is *not* a safety framework or production-ready solution.

Explore, modify, and break things — that's the point! 🧠🚀
