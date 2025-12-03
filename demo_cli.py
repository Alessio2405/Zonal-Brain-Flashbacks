# demo_cli.py

import asyncio
import sys

from brain_zonal_council import BrainZonalCouncil


async def main():
    if len(sys.argv) > 1:
        # Allow: python demo_cli.py "your question here"
        user_query = " ".join(sys.argv[1:])
    else:
        # Fallback: interactive input
        print("Enter your question (Ctrl+C to exit):")
        user_query = input("> ")

    brain = BrainZonalCouncil()

    print("\n[BrainZonalCouncil] Thinking...\n")
    result = await brain.run(user_query, debug=True)

    print("=== FINAL ANSWER ===")
    print(result["final_answer"])
    print()

    print("=== META INFO ===")
    print(f"Stance zone:          {result['stance_zone']}")
    print(f"Primary cognitive:    {result['primary_cognitive_zone']}")
    print(f"Secondary cognitive:  {result['secondary_cognitive_zone']}")
    print("Cognitive scores:")
    for z, score in result["cognitive_scores"].items():
        print(f"  - {z}: {score:.3f}")

    if result["flashbacks_used"]:
        print("\nFlashbacks used (local memory):")
