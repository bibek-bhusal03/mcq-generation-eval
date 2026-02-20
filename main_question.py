#!/usr/bin/env python3
"""Entry point for question evaluation."""
import asyncio
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import typer
import sys

sys.path.append(str(Path(__file__).parent / "src"))

from core.config import settings, EvalMode
from common.data_loader import SciQDataLoader
from question_eval.pipeline import QuestionEvalPipeline
from common.analysis import ResultsAnalyzer

app = typer.Typer()
console = Console()

@app.command()
def evaluate(
    sample_size: int = typer.Option(settings.sample_size, help="Number of samples"),
    batch_size: int = typer.Option(settings.batch_size, help="Batch size"),
    sampling_method: str = typer.Option(settings.sampling_method, help="Sampling method"),
    save_data: bool = typer.Option(True, help="Save transformed data"),
):
    """Run question evaluation."""
    settings.sample_size = sample_size
    settings.batch_size = batch_size
    settings.sampling_method = sampling_method

    console.print("[bold green]Starting question evaluation...[/bold green]")

    async def run_eval():
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
            task1 = progress.add_task("[cyan]Loading data...", total=None)
            data_loader = SciQDataLoader(split="test")
            all_items = data_loader.load()
            progress.update(task1, completed=1)
            
            task2 = progress.add_task("[cyan]Sampling items...", total=None)
            items = data_loader.sample_items(all_items)
            progress.update(task2, completed=1)
            
            if save_data:
                data_loader.save_to_disk(items, "sampled_data_question.json")
            
            task3 = progress.add_task("[cyan]Running evaluation...", total=len(items))
            pipeline = QuestionEvalPipeline(mode=EvalMode.QUESTION)
            results = await pipeline.run_evaluation(items)
            progress.update(task3, completed=len(items))
            
            task4 = progress.add_task("[cyan]Analyzing results...", total=None)
            analyzer = ResultsAnalyzer(results, mode=EvalMode.QUESTION)
            progress.update(task4, completed=1)
            
            task5 = progress.add_task("[cyan]Generating outputs...", total=None)
            analyzer.save_results()
            analyzer.plot_metrics_distribution()
            analyzer.generate_report()
            progress.update(task5, completed=1)
        
        analyzer.display_summary_table()
        await pipeline.close()
        console.print("\n[bold green]Question evaluation complete![/bold green]")

    asyncio.run(run_eval())

if __name__ == "__main__":
    app()