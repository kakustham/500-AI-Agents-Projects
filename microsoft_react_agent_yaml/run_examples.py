"""
Quick demo: run several example queries through the ReactAgent.

Usage:
    python run_examples.py
"""

import asyncio
from react_agent import ReactAgent

EXAMPLES = [
    "What is 15% of 280?",
    "Who invented the World Wide Web and when?",
    "What is the current UTC date and time?",
    "Calculate the area of a circle with radius 7 (use pi * r^2).",
    "Give me a brief summary of quantum computing.",
]


async def main() -> None:
    agent = ReactAgent()

    for i, query in enumerate(EXAMPLES, 1):
        print(f"\n{'='*60}")
        print(f"Example {i}: {query}")
        print("=" * 60)
        answer = await agent.run(query)
        print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
