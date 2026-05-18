"""
main.py — Entry point for the Agentic AI Project.

Run:  python main.py
      python main.py --task "Train a logistic regression on wine dataset"
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.rule import Rule

# ── bootstrap ────────────────────────────────────────────────────────────────
load_dotenv()                          # loads ANTHROPIC_API_KEY from .env
sys.path.insert(0, os.getcwd())        # make src importable without install

from src.agent import DataScienceAgent  # noqa: E402

console = Console()

# ── example tasks showcasing different agent capabilities ────────────────────
EXAMPLE_TASKS = [
    # Basic: load + describe
    "Load the iris dataset and give me a statistical summary.",

    # Visualisation
    "Load the iris dataset, then create a correlation heatmap.",

    # Training
    "Load the wine dataset, describe it, and train a random forest. "
    "Tell me the top 3 most important features.",

    # Full pipeline
    "Load the iris dataset, describe it, visualise with a pairplot, "
    "train a logistic regression, then predict the class for a flower "
    "with sepal length=5.1, sepal width=3.5, petal length=1.4, petal width=0.2.",

    # Compare models
    "Load breast_cancer, train both random_forest and logistic_regression "
    "and tell me which is more accurate.",
]


def main():
    parser = argparse.ArgumentParser(
        description="Agentic AI – Data Science Agent powered by Claude"
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        default=None,
        help="Custom task string. Omit to pick from the example menu.",
    )
    parser.add_argument(
        "--example", "-e",
        type=int,
        default=None,
        choices=range(1, len(EXAMPLE_TASKS) + 1),
        metavar=f"1-{len(EXAMPLE_TASKS)}",
        help="Run a numbered example task directly.",
    )
    args = parser.parse_args()

    # ── select task ───────────────────────────────────────────────────────
    if args.task:
        task = args.task

    elif args.example:
        task = EXAMPLE_TASKS[args.example - 1]

    else:
        console.print(Rule("[bold]Agentic AI — Data Science Agent[/bold]"))
        console.print("\n[bold cyan]Example tasks:[/bold cyan]\n")
        for i, t in enumerate(EXAMPLE_TASKS, 1):
            console.print(f"  [bold]{i}.[/bold] {t}\n")

        choice = console.input(
            "[bold]Enter task number (1-5) or press Enter to type your own:[/bold] "
        ).strip()

        if choice.isdigit() and 1 <= int(choice) <= len(EXAMPLE_TASKS):
            task = EXAMPLE_TASKS[int(choice) - 1]
        else:
            task = console.input("[bold]Enter your custom task:[/bold] ").strip()
            if not task:
                console.print("[red]No task provided. Exiting.[/red]")
                sys.exit(0)

    # ── create outputs directory ──────────────────────────────────────────
    os.makedirs("data", exist_ok=True)

    # ── run agent ─────────────────────────────────────────────────────────
    console.print(Rule())
    agent  = DataScienceAgent()
    result = agent.run(task)

    # check if a plot was saved
    if os.path.exists("data/plot.png"):
        console.print("\n[bold green]📊 Chart saved to:[/bold green] data/plot.png")

    console.print(Rule("[dim]Done[/dim]"))
    return result


if __name__ == "__main__":
    main()
