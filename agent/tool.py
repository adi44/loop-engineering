import json
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    """
    A single capability the agent can invoke.

    `parameters` is a JSON Schema dict — same format OpenAI expects.
    `fn` is the actual Python function. It receives kwargs matching the schema.
    """
    name: str
    description: str
    parameters: dict
    fn: Callable

    def to_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, **kwargs) -> str:
        try:
            result = self.fn(**kwargs)
            return str(result)
        except Exception as e:
            return f"Error: {e}"


class ToolRegistry:
    """Holds all tools the agent has access to."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self._tools[name]

    def to_openai(self) -> list[dict]:
        return [t.to_openai() for t in self._tools.values()]

    def __repr__(self):
        return f"ToolRegistry({list(self._tools.keys())})"
