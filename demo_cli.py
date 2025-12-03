import asyncio

from brain_zonal_council import BrainZonalCouncil


async def main():
    brain = BrainZonalCouncil()
    print("Zonal Brain + Council CLI. Type 'quit' or 'exit' to stop.\n")
    while True:
        q = input("You: ")
        if q.strip().lower() in {"quit", "exit"}:
            break

        result = await brain.run(q, debug=True)
        print("\n[FINAL ANSWER]")
        print(result["final_answer"])
        print(f"\n[STANCE] {result['stance_zone']}")
        print(f"[COGNITIVE] primary={result['primary_cognitive_zone']}, "
              f"secondary={result['secondary_cognitive_zone']}")
        if result["flashbacks_used"]:
            print(f"[FLASHBACKS USED] {len(result['flashbacks_used'])}")
        else:
            print("[FLASHBACKS USED] none")

        print("\n-----------------------------\n")


if __name__ == "__main__":
    asyncio.run(main())
