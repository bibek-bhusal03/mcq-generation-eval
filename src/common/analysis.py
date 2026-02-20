import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from pathlib import Path
from rich.console import Console
from rich.table import Table
from core.config import settings, EvalMode

console = Console()

class ResultsAnalyzer:
    """Analyze evaluation results."""
   
    def __init__(self, results: List[Dict[str, Any]], mode: EvalMode):
        self.results = results
        self.mode = mode
        self.df = self._create_dataframe()
   
    def _create_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame."""
        data = []
       
        for result in self.results:
            if result['status'] != 'success':
                continue
           
            row = {
                'sciq_id': result['sciq_id'],
                'question': result['question'],
            }
            if self.mode == EvalMode.OPTION:
                row.update({
                    'option_similarity': result.get('option_similarity', {}).get('average_similarity', 0),
                    'answer_correctness_norm': result.get('answer_correctness', {}).get('normalized', 0),
                    'faithfulness_norm': result.get('faithfulness', {}).get('average_normalized', 0)
                })
            elif self.mode == EvalMode.QUESTION:
                row.update({
                    'question_similarity': result.get('question_similarity', 0),
                })
            data.append(row)
       
        return pd.DataFrame(data)
   
    def calculate_summary_statistics(self) -> Dict[str, Any]:
        """Calculate comprehensive statistics."""
        if self.df.empty:
            return {}
       
        stats = {}
        if self.mode == EvalMode.OPTION:
            metrics = ['option_similarity', 'answer_correctness_norm', 'faithfulness_norm']
        elif self.mode == EvalMode.QUESTION:
            metrics = ['question_similarity']
        
        for metric in metrics:
            values = self.df[metric].dropna()
            if len(values) > 0:
                stats[metric] = {
                    'mean': float(values.mean()),
                    'median': float(values.median()),
                    'std': float(values.std()),
                    'min': float(values.min()),
                    'max': float(values.max()),
                    'count': int(len(values)),
                    'q25': float(values.quantile(0.25)),
                    'q75': float(values.quantile(0.75))
                }
       
        # Overall success rate
        total_items = len(self.results)
        successful_items = len(self.df)
        stats['overall'] = {
            'total_items': total_items,
            'successful_items': successful_items,
            'success_rate': successful_items / total_items if total_items > 0 else 0
        }
       
        return stats
   
    def display_summary_table(self):
        """Display summary statistics in a table."""
        stats = self.calculate_summary_statistics()
       
        table = Table(title=f"{self.mode.value.capitalize()} Evaluation Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Mean", style="green")
        table.add_column("Std", style="yellow")
        table.add_column("Min", style="red")
        table.add_column("Max", style="red")
        table.add_column("Count", style="blue")
       
        if self.mode == EvalMode.OPTION:
            metric_display = {
                'option_similarity': 'Option Similarity',
                'answer_correctness_norm': 'Answer Correctness (0-1)',
                'faithfulness_norm': 'Faithfulness (0-1)'
            }
        elif self.mode == EvalMode.QUESTION:
            metric_display = {
                'question_similarity': 'Question Similarity'
            }
        
        for metric_key, metric_name in metric_display.items():
            if metric_key in stats:
                s = stats[metric_key]
                table.add_row(
                    metric_name,
                    f"{s['mean']:.3f}",
                    f"{s['std']:.3f}",
                    f"{s['min']:.3f}",
                    f"{s['max']:.3f}",
                    str(s['count'])
                )
       
        console.print(table)
       
        overall = stats.get('overall', {})
        if overall:
            console.print(f"\n[bold]Overall Statistics:[/bold]")
            console.print(f"Total items: {overall['total_items']}")
            console.print(f"Successful evaluations: {overall['successful_items']}")
            console.print(f"Success rate: {overall['success_rate']:.1%}")
   
    def plot_metrics_distribution(self, save_path: Path = None):
        """Create visualization of metric distributions."""
        subdir = settings.get_results_subdir(self.mode)
        if save_path is None:
            save_path = subdir / f"metrics_distribution_{self.mode.value}.png"
       
        if self.df.empty:
            console.print("[red]No data to plot![/red]")
            return None
       
        if self.mode == EvalMode.OPTION:
            metrics_to_plot = [
                ('option_similarity', 'Option Similarity'),
                ('answer_correctness_norm', 'Answer Correctness'),
                ('faithfulness_norm', 'Faithfulness')
            ]
        elif self.mode == EvalMode.QUESTION:
            metrics_to_plot = [
                ('question_similarity', 'Question Similarity')
            ]
       
        n_metrics = len(metrics_to_plot)
        if n_metrics == 0:
            return None
       
        n_cols = min(2, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols
       
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        axes = [axes] if n_metrics == 1 else axes.flatten()
       
        for idx, (metric_col, metric_name) in enumerate(metrics_to_plot):
            ax = axes[idx]
            values = self.df[metric_col].dropna()
            if len(values) > 0:
                sns.histplot(values, ax=ax, kde=True, bins=20)
                ax.axvline(values.mean(), color='red', linestyle='--', label=f'Mean: {values.mean():.3f}')
                ax.set_title(f'{metric_name} Distribution', fontsize=12)
                ax.set_xlabel('Score')
                ax.set_ylabel('Frequency')
                ax.legend()
       
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
       
        console.print(f"[green]Plot saved to: {save_path}[/green]")
        return save_path
   
    def generate_report(self, save_path: Path = None) -> str:
        """Generate comprehensive evaluation report."""
        subdir = settings.get_results_subdir(self.mode)
        if save_path is None:
            save_path = subdir / f"evaluation_report_{self.mode.value}.md"
       
        stats = self.calculate_summary_statistics()
       
        report = f"# {self.mode.value.capitalize()} Evaluation Report\n\n"
       
        report += "## Key Metrics Summary\n\n"
        report += "| Metric | Mean | Median | Std Dev | Min | Max |\n"
        report += "|--------|------|--------|---------|-----|-----|\n"
       
        if self.mode == EvalMode.OPTION:
            metric_display = {
                'option_similarity': 'Option Similarity',
                'answer_correctness_norm': 'Answer Correctness (0-1)',
                'faithfulness_norm': 'Faithfulness (0-1)'
            }
        elif self.mode == EvalMode.QUESTION:
            metric_display = {
                'question_similarity': 'Question Similarity'
            }
       
        for metric_key, metric_name in metric_display.items():
            if metric_key in stats:
                s = stats[metric_key]
                report += f"| {metric_name} | {s['mean']:.3f} | {s['median']:.3f} | {s['std']:.3f} | {s['min']:.3f} | {s['max']:.3f} |\n"
       
        # Save report
        with open(save_path, 'w') as f:
            f.write(report)
       
        console.print(f"[green]Report saved to: {save_path}[/green]")
        return report
   
    def save_results(self, filename: str = f"{EvalMode.OPTION.value}_results.json"):
        """Save all results to disk."""
        subdir = settings.get_results_subdir(self.mode)
       
        filepath = subdir / filename
       
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
       
        csv_path = subdir / f"{self.mode.value}_results.csv"
        self.df.to_csv(csv_path, index=False)
       
        console.print(f"[green]Results saved to {filepath} and {csv_path}[/green]")
        return filepath, csv_path