"""
Microsoft Semantic Kernel — ReAct Agent driven by YAML configuration.

Architecture
------------
config/agent_config.yaml      → model, tools, ReAct loop settings
prompts/react_system_prompt.yaml → system prompt + few-shot examples
tools/tool_registry.py        → pure-Python tool implementations

The agent follows the canonical ReAct loop:
  Thought → Action → Action Input → Observation → … → Final Answer
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

# Semantic Kernel imports
import semantic_kernel as sk
from semantic_kernel.connectors.ai.open_ai import (
    AzureChatCompletion,
    OpenAIChatCompletion,
)
from semantic_kernel.contents import ChatHistory
from semantic_kernel.connectors.ai.open_ai.prompt_execution_settings.open_ai_prompt_execution_settings import (
    OpenAIChatPromptExecutionSettings,
)

from tools.tool_registry import TOOL_FUNCTIONS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CONFIG_DIR = Path(__file__).parent / "config"
PROMPT_DIR = Path(__file__).parent / "prompts"


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _setup_logging(cfg: dict) -> logging.Logger:
    log_cfg = cfg.get("logging", {})
    logging.basicConfig(
        level=log_cfg.get("level", "INFO"),
        format=log_cfg.get("format", "%(asctime)s | %(levelname)s | %(message)s"),
    )
    return logging.getLogger("ReactAgent")


# ---------------------------------------------------------------------------
# Tool manager
# ---------------------------------------------------------------------------

class ToolManager:
    """Loads enabled tools from config and dispatches calls."""

    def __init__(self, tool_configs: list[dict]) -> None:
        self._tools: dict[str, dict] = {}
        for tc in tool_configs:
            if tc.get("enabled", True):
                name = tc["name"]
                if name in TOOL_FUNCTIONS:
                    self._tools[name] = tc

    @property
    def names(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def descriptions(self) -> str:
        lines = []
        for name, cfg in self._tools.items():
            lines.append(f"- {name}: {cfg['description']}")
        return "\n".join(lines)

    def call(self, name: str, raw_input: str) -> str:
        if name not in self._tools:
            return f"Unknown tool '{name}'. Available: {self.names}"
        try:
            kwargs: dict[str, Any] = json.loads(raw_input) if raw_input.strip() else {}
        except json.JSONDecodeError:
            kwargs = {"expression": raw_input} if name == "calculator" else {"query": raw_input}

        fn = TOOL_FUNCTIONS[name]
        # map common JSON keys to function signatures
        sig_map = {
            "calculator": lambda k: k.get("expression", k.get("query", "")),
            "wikipedia": lambda k: k.get("topic", k.get("query", "")),
            "web_search": lambda k: (k.get("query", ""), k.get("max_results", 5)),
            "datetime": lambda k: (),
        }
        try:
            arg = sig_map.get(name, lambda k: k)(kwargs)
            if isinstance(arg, tuple):
                return str(fn(*arg)) if arg else str(fn())
            return str(fn(arg))
        except Exception as exc:
            return f"Tool error: {exc}"


# ---------------------------------------------------------------------------
# Semantic Kernel chat service factory
# ---------------------------------------------------------------------------

def _build_chat_service(model_cfg: dict) -> tuple[sk.Kernel, str]:
    kernel = sk.Kernel()
    provider = model_cfg.get("provider", "openai")
    service_id = "chat"

    if provider == "azure_openai":
        service = AzureChatCompletion(
            service_id=service_id,
            deployment_name=model_cfg["deployment"],
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=model_cfg.get("api_version", "2024-08-01-preview"),
        )
    else:
        service = OpenAIChatCompletion(
            service_id=service_id,
            ai_model_id=model_cfg.get("deployment", "gpt-4o"),
            api_key=os.environ["OPENAI_API_KEY"],
        )

    kernel.add_service(service)
    return kernel, service_id


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

class ReactAgent:
    """ReAct agent powered by Microsoft Semantic Kernel and YAML config."""

    def __init__(self, config_path: Path = CONFIG_DIR / "agent_config.yaml") -> None:
        self.cfg = _load_yaml(config_path)
        self.log = _setup_logging(self.cfg)
        self.prompt_cfg = _load_yaml(PROMPT_DIR / "react_system_prompt.yaml")
        self.tools = ToolManager(self.cfg.get("tools", []))
        self.react_cfg = self.cfg.get("react", {})
        self.kernel, self.service_id = _build_chat_service(self.cfg["model"])
        self._exec_settings = OpenAIChatPromptExecutionSettings(
            service_id=self.service_id,
            temperature=self.cfg["model"].get("temperature", 0.0),
            max_tokens=self.cfg["model"].get("max_tokens", 4096),
        )
        self.log.info("ReactAgent initialised | tools=%s", self.tools.names)

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _system_prompt(self) -> str:
        raw: str = self.prompt_cfg["system_prompt"]
        return raw.format(
            tool_descriptions=self.tools.descriptions,
            tool_names=", ".join(self.tools.names),
        )

    def _parse_action(self, text: str) -> tuple[str | None, str | None]:
        """Extract (action_name, action_input) from the LLM output."""
        action_pfx = self.react_cfg.get("action_prefix", "Action:")
        input_pfx = self.react_cfg.get("action_input_prefix", "Action Input:")

        action_match = re.search(rf"{re.escape(action_pfx)}\s*(.+)", text)
        input_match = re.search(rf"{re.escape(input_pfx)}\s*([\s\S]+?)(?=\nThought:|\nAction:|\nObservation:|$)", text)

        action = action_match.group(1).strip() if action_match else None
        action_input = input_match.group(1).strip() if input_match else "{}"
        return action, action_input

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self, user_query: str) -> str:
        history = ChatHistory()
        history.add_system_message(self._system_prompt())
        history.add_user_message(user_query)

        max_iter = self.react_cfg.get("max_iterations", 10)
        stop_seq = self.react_cfg.get("stop_sequence", "Final Answer:")
        obs_pfx = self.react_cfg.get("observation_prefix", "Observation:")

        self.log.info("Query: %s", user_query)

        for iteration in range(1, max_iter + 1):
            self.log.debug("--- Iteration %d ---", iteration)

            chat_service = self.kernel.get_service(self.service_id)
            response = await chat_service.get_chat_message_contents(
                chat_history=history,
                settings=self._exec_settings,
                kernel=self.kernel,
            )
            assistant_text: str = response[0].content
            self.log.info("LLM:\n%s", assistant_text)

            # Final answer reached?
            if stop_seq in assistant_text:
                final = assistant_text.split(stop_seq, 1)[1].strip()
                self.log.info("Final Answer: %s", final)
                return final

            # Parse and execute tool
            action, action_input = self._parse_action(assistant_text)
            if not action:
                # No action found — treat entire response as final answer
                return assistant_text.strip()

            observation = self.tools.call(action, action_input or "{}")
            self.log.info("Tool=%s | Input=%s | Observation=%s", action, action_input, observation)

            # Append assistant turn + observation into history
            history.add_assistant_message(assistant_text)
            history.add_user_message(f"{obs_pfx} {observation}")

        return "Max iterations reached without a final answer."


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

async def _main() -> None:
    import asyncio

    agent = ReactAgent()
    print("Microsoft Semantic Kernel — ReAct Agent (YAML config)")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in {"quit", "exit", "q"}:
            break
        answer = await agent.run(query)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
