#!/usr/bin/env python3
"""
Entry point for the from-scratch ReAct agent.

Usage:
  python main.py                        # interactive REPL
  python main.py --goal "your goal"     # single-shot
  python main.py --model gpt-4o-mini    # override model
"""
import argparse
import os
import sys

from agent import LLM, Agent, ToolRegistry
from tools import calculator, web_search


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(calculator)
    registry.register(web_search)
    return registry


def run_once(agent: Agent, goal: str) -> None:
    print(f"\nGoal: {goal}")
    print("-" * 60)
    answer = agent.run(goal)
    print("\nAnswer:", answer)


def repl(agent: Agent) -> None:
    print("Agent ready. Type your goal, or 'quit' to exit.\n")
    while True:
        try:
            goal = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not goal:
            continue
        if goal.lower() in ("quit", "exit", "q"):
            break
        run_once(agent, goal)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct agent from scratch")
    parser.add_argument("--goal", help="Run a single goal and exit")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    parser.add_argument("--max-steps", type=int, default=20, help="Max ReAct steps per run")
    parser.add_argument("--quiet", action="store_true", help="Suppress step-by-step output")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        sys.exit("Error: OPENAI_API_KEY environment variable not set.")

    registry = build_registry()

    with LLM(api_key=api_key, model=args.model) as llm:
        agent = Agent(
            llm=llm,
            registry=registry,
            max_steps=args.max_steps,
            verbose=not args.quiet,
        )

        if args.goal:
            run_once(agent, args.goal)
        else:
            repl(agent)


if __name__ == "__main__":
    main()
