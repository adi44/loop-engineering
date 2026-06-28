import json
from .llm import LLM
from .tool import ToolRegistry

_DEFAULT_SYSTEM = (
    "You are a capable agent. Break the user's goal into steps. "
    "Use tools when needed. When you have a complete answer, respond directly."
)

# ANSI colour codes — used only when verbose=True
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_CYAN   = "\033[36m"
_YELLOW = "\033[33m"
_GREEN  = "\033[32m"
_BLUE   = "\033[34m"
_PURPLE = "\033[35m"


def _log(label: str, colour: str, text: str, indent: int = 0) -> None:
    pad = "  " * indent
    print(f"{pad}{colour}{_BOLD}[{label}]{_RESET} {text}")


class Agent:
    """
    The ReAct loop:

        while not done:
            THINK  → call LLM with current message history
            ACT    → if LLM returned tool_calls, execute each tool
            OBSERVE→ append tool results back into the conversation
            (repeat)
            ANSWER → LLM returned plain text, no tool calls → done

    This is the entire agent. No magic. The loop IS the product.
    """

    def __init__(
        self,
        llm: LLM,
        registry: ToolRegistry,
        system_prompt: str = _DEFAULT_SYSTEM,
        max_steps: int = 20,
        verbose: bool = True,
    ):
        self._llm = llm
        self._registry = registry
        self._system = system_prompt
        self._max_steps = max_steps
        self._verbose = verbose

    def run(self, goal: str) -> str:
        messages: list[dict] = [
            {"role": "system", "content": self._system},
            {"role": "user",   "content": goal},
        ]

        if self._verbose:
            print()
            _log("GOAL", _PURPLE, goal)
            _log("TOOLS", _DIM, f"available: {[t['function']['name'] for t in self._registry.to_openai()]}")
            print()

        for step in range(1, self._max_steps + 1):

            if self._verbose:
                _log(f"STEP {step}", _BOLD, f"sending {len(messages)} messages to LLM")

            # ── THINK ────────────────────────────────────────────────────────
            response = self._llm.chat(messages, self._registry.to_openai())
            messages.append(response)

            thinking = response.get("content") or ""
            tool_calls = response.get("tool_calls")

            if self._verbose and thinking:
                _log("THINK", _CYAN, thinking, indent=1)

            # ── ANSWER (no tool calls → loop ends) ───────────────────────────
            if not tool_calls:
                if self._verbose:
                    print()
                    _log("ANSWER", _GREEN, thinking)
                    print()
                return thinking

            # ── ACT + OBSERVE ─────────────────────────────────────────────────
            for tc in tool_calls:
                name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"] or "{}")

                if self._verbose:
                    _log("ACT", _YELLOW, f"{name}({_fmt(args)})", indent=1)

                tool   = self._registry.get(name)
                result = tool.run(**args)

                if self._verbose:
                    _log("OBSERVE", _BLUE, result[:400], indent=1)

                # Tool result goes back into the conversation
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      result,
                })

            if self._verbose:
                print()

        return "Reached max steps without a final answer."


def _fmt(args: dict) -> str:
    """Compact single-line representation of tool args for logging."""
    return ", ".join(f"{k}={v!r}" for k, v in args.items())
