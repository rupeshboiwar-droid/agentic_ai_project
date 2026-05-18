"""
agent.py — Agentic loop powered by Claude + Tool Use.

The agent receives a user task, decides which tools to call,
executes them, feeds results back to Claude, and repeats until
Claude produces a final text answer (no more tool calls).
"""

import json
import os
from typing import Optional

import anthropic
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from src.tools import TOOL_REGISTRY, TOOL_SCHEMAS

console = Console()

MODEL   = "claude-sonnet-4-20250514"
MAX_ITER = 10   # safety cap on agentic loops

SYSTEM_PROMPT = """You are a data-science agent with access to five tools:
  1. load_dataset   – load a dataset into memory
  2. describe_dataset – summarise it statistically
  3. visualize_data – generate charts (saved to data/plot.png)
  4. train_model    – fit a classifier and return metrics
  5. predict        – classify a single sample

Workflow:
- Always start by loading the dataset the user mentions (default: iris).
- Use tools in a logical sequence: load → describe → visualise → train → predict.
- After each tool result, decide whether another tool call is needed.
- When you have enough information, write a clear, human-friendly final answer.
- Include specific numbers from tool results in your final answer.
- Keep reasoning concise; act efficiently.
"""


class DataScienceAgent:
    """Agentic loop: Claude decides which tools to call, we execute them."""

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. "
                "Add it to your .env file or export it in your shell."
            )
        self.client   = anthropic.Anthropic(api_key=key)
        self.messages: list[dict] = []

    # ── public API ────────────────────────────────────────────────────────

    def run(self, user_task: str) -> str:
        """Run the agent on a user task and return the final answer."""
        console.print(
            Panel(f"[bold cyan]Task:[/bold cyan] {user_task}",
                  title="🤖 Agent Start", border_style="cyan")
        )

        self.messages = [{"role": "user", "content": user_task}]

        for iteration in range(1, MAX_ITER + 1):
            console.print(f"\n[dim]── Iteration {iteration} ──[/dim]")

            response = self.client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=self.messages,
            )

            # append assistant message
            self.messages.append(
                {"role": "assistant", "content": response.content}
            )

            # ── check stop condition ──────────────────────────────────
            if response.stop_reason == "end_turn":
                final = self._extract_text(response.content)
                console.print(
                    Panel(final, title="✅ Final Answer",
                          border_style="green")
                )
                return final

            # ── process tool calls ────────────────────────────────────
            if response.stop_reason == "tool_use":
                tool_results = self._execute_tools(response.content)
                self.messages.append(
                    {"role": "user", "content": tool_results}
                )
            else:
                # unexpected stop reason
                break

        return "Agent exceeded maximum iterations. Partial results may be available."

    # ── private helpers ───────────────────────────────────────────────────

    def _execute_tools(self, content_blocks) -> list[dict]:
        """Execute all tool_use blocks and return a tool_result list."""
        results = []
        for block in content_blocks:
            if block.type != "tool_use":
                continue

            name   = block.name
            inputs = block.input
            tid    = block.id

            console.print(
                f"  [yellow]🔧 Calling tool:[/yellow] [bold]{name}[/bold]"
            )
            console.print(
                Syntax(json.dumps(inputs, indent=2), "json",
                       theme="monokai", line_numbers=False)
            )

            # dispatch to the actual Python function
            fn = TOOL_REGISTRY.get(name)
            if fn is None:
                result = {"error": f"Tool '{name}' not found."}
            else:
                try:
                    result = fn(**inputs)
                except Exception as exc:
                    result = {"error": str(exc)}

            console.print(
                f"  [green]✓ Result:[/green] "
                f"{json.dumps(result, indent=2)[:400]}…"
                if len(str(result)) > 400
                else f"  [green]✓ Result:[/green] {json.dumps(result, indent=2)}"
            )

            results.append(
                {
                    "type":        "tool_result",
                    "tool_use_id": tid,
                    "content":     json.dumps(result),
                }
            )
        return results

    @staticmethod
    def _extract_text(content_blocks) -> str:
        """Pull plain text from content blocks."""
        parts = [b.text for b in content_blocks if hasattr(b, "text")]
        return "\n".join(parts).strip()
