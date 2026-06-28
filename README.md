# Agent from Scratch

A raw ReAct agent — no frameworks, no magic. The loop is the product.

## Architecture

```
main.py              ← entry point (REPL + --goal one-shot)
agent/
  llm.py             ← thin httpx wrapper around OpenAI chat completions
  tool.py            ← Tool dataclass + ToolRegistry
  loop.py            ← Agent: the ReAct loop
tools/
  calculator.py      ← eval-based math tool (restricted to math module)
  web_search.py      ← Serper.dev web search tool
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."
export SERPER_API_KEY="..."   # optional — enables web_search tool
```

## Run

```bash
# Interactive REPL
python main.py

# Single goal
python main.py --goal "What is sqrt(144) + 2^8?"

# Override model
python main.py --model gpt-4o-mini --goal "Summarise today's AI news"

# Quiet (suppress step-by-step tool output)
python main.py --quiet --goal "What is 3 * 7?"
```

## Adding a tool

```python
from agent.tool import Tool

my_tool = Tool(
    name="my_tool",
    description="What it does.",
    parameters={
        "type": "object",
        "properties": {"arg": {"type": "string", "description": "..."}},
        "required": ["arg"],
    },
    fn=lambda arg: f"result for {arg}",
)
```

Register it in `main.py`:

```python
registry.register(my_tool)
```
