# mcq-eval

Fast, offline evaluation pipeline for LLM-generated multiple-choice questions  
(using SciQ dataset + open Ollama models)

<img src="https://img.shields.io/badge/Python-3.12+-blue?style=flat-square&logo=python&logoColor=white"> <img src="https://img.shields.io/badge/Ollama-supported-green?style=flat-square"> <img src="https://img.shields.io/badge/async-fast-orange?style=flat-square">

## What it does

Evaluates automatically generated MCQs on two modes: option generation and question generation.

| Mode          | Metrics                                                               | What it measures                        |
| ------------- | --------------------------------------------------------------------- | --------------------------------------- |
| Option Eval   | Option Similarity, Answer Correctness (embedding), Faithfulness (LLM) | Quality of generated options vs gold    |
| Question Eval | Question Similarity (embedding)                                       | How close generated question is to gold |

→ No LangChain, no heavy dependencies, fully async, Ollama-only

## Features

- Async batch generation & judging (4–12 concurrent calls)
- Configurable via `.env` (models, concurrency, sample size, …)
- Separate results folders for each mode
- Rich console output + progress bars
- Intermediate checkpoints every batch
- Summary statistics, distribution plots, markdown report

## Quick Start

```bash
# 1. Clone & enter directory
git clone https://github.com/yourusername/mcq-eval.git
cd mcq-eval

# 2. Install with uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# 3. Copy and configure .env
cp .env.example .env
# → edit OLLAMA_BASE_URL, sample_size, models, concurrency

# 4. Run option eval (example: 100 questions)
uv run python main_option.py --sample-size 100 --batch-size 8

# Run question eval
uv run python main_question.py --sample-size 100 --batch-size 8

# Analyze previous results (specify file)
python cli.py analyze results/option/option_results.json
```
