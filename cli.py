#!/usr/bin/env python3
"""CLI for analysis."""
from pathlib import Path
import typer
import json
import sys

sys.path.append(str(Path(__file__).parent / "src"))

from common.analysis import ResultsAnalyzer

app = typer.Typer()

@app.command()
def analyze(
    results_file: Path = typer.Argument(..., help="JSON results file to analyze"),
    generate_plots: bool = typer.Option(True, help="Generate visualization plots"),
    mode: str = typer.Option("option", help="Mode: option or question"),
):
    """Analyze existing evaluation results."""
    if not results_file.exists():
        print(f"Error: File {results_file} does not exist")
        return

    with open(results_file, 'r') as f:
        results = json.load(f)

    analyzer = ResultsAnalyzer(results, mode=mode)
    analyzer.display_summary_table()

    if generate_plots:
        analyzer.plot_metrics_distribution()

    analyzer.generate_report()

if __name__ == "__main__":
    app()