# Simple placeholder for logging
from rich.console import Console

console = Console()

def log_info(message: str):
    console.print(f"[bold blue]{message}[/bold blue]")