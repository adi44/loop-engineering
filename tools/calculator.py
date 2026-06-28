import math
from agent.tool import Tool

_SAFE_GLOBALS = {"__builtins__": {}, **vars(math)}


def _calculate(expression: str) -> str:
    # Restricted eval — only math module functions, no builtins
    result = eval(expression, _SAFE_GLOBALS)
    return str(result)


calculator = Tool(
    name="calculator",
    description="Evaluate a mathematical expression. Use Python math syntax (e.g. 'sqrt(144) + 2**8'). Supports all functions from Python's math module.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A valid Python math expression",
            }
        },
        "required": ["expression"],
    },
    fn=_calculate,
)
