# Microsoft Semantic Kernel — ReAct Agent (YAML Config)

A **ReAct (Reasoning + Acting)** agent built with **Microsoft Semantic Kernel**, where every knob — model, tools, prompt style, and loop settings — is controlled from a single YAML file.

## Architecture

```
microsoft_react_agent_yaml/
├── config/
│   └── agent_config.yaml          ← model, tools, ReAct loop settings
├── prompts/
│   └── react_system_prompt.yaml   ← system prompt + few-shot examples
├── tools/
│   ├── __init__.py
│   └── tool_registry.py           ← pure-Python tool implementations
├── react_agent.py                 ← core ReAct loop (Semantic Kernel)
├── run_examples.py                ← demo script
├── requirements.txt
└── .env.example
```

## ReAct Loop

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│  Thought: reason about the task │
│  Action: pick a tool            │
│  Action Input: JSON args        │
└────────────┬────────────────────┘
             │
             ▼
       Execute Tool
             │
             ▼
┌─────────────────────────────────┐
│  Observation: tool result       │
└────────────┬────────────────────┘
             │
       (repeat up to max_iterations)
             │
             ▼
    Final Answer: ✅
```

## Available Tools

| Tool | Description |
|---|---|
| `calculator` | Safely evaluate math expressions |
| `wikipedia` | Fetch Wikipedia article summaries |
| `web_search` | DuckDuckGo Instant Answer (no key needed) |
| `datetime` | Return current UTC date/time |
| `weather` | Current weather (requires API key, disabled by default) |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set credentials
cp .env.example .env
# Edit .env with your Azure OpenAI or OpenAI key

# 3. (Optional) Edit config/agent_config.yaml to choose provider / tools

# 4. Run the interactive CLI
python react_agent.py

# 5. Or run the bundled examples
python run_examples.py
```

## Configuration Reference

### `config/agent_config.yaml`

```yaml
model:
  provider: azure_openai   # azure_openai | openai
  deployment: gpt-4o
  temperature: 0.0
  max_tokens: 4096

react:
  max_iterations: 10       # safety cap on Thought/Act/Observe cycles
  stop_sequence: "Final Answer:"

tools:
  - name: calculator
    enabled: true
  - name: web_search
    enabled: true
    max_results: 5
```

### `prompts/react_system_prompt.yaml`

Customise the system prompt and add few-shot examples without touching Python code.

## Example Session

```
You: What is the square root of 2025 plus the year Wikipedia was founded?

Thought: I need two pieces of information.
Action: calculator
Action Input: {"expression": "2025 ** 0.5"}
Observation: 45.0

Thought: Now I need the founding year of Wikipedia.
Action: wikipedia
Action Input: {"topic": "Wikipedia"}
Observation: Wikipedia is a free online encyclopedia … launched on January 15, 2001 …

Thought: sqrt(2025) = 45, Wikipedia founded in 2001. 45 + 2001 = 2046.
Final Answer: 2046
```
