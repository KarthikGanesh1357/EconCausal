# CausalEcon - Causal Inference for Economics

An AgentOS application for economic causal inference analysis, powered by local LLMs via Ollama.

## Features

- **Study Design**: Recommends appropriate causal inference methods based on research questions
- **Statistical Analysis**: Executes computations for DiD, RDD, IV, Synthetic Control, PSM, Panel models
- **Interpretation**: Translates statistical results into economic insights
- **Data Fetching**: Retrieves economic data from web sources

## Architecture

```
CausalEcon Team
├── Study Designer Agent - Recommends causal methods
├── Analyzer Agent - Runs statistical computations
├── Interpreter Agent - Explains results economically
└── Data Fetcher Agent - Retrieves web data
```

## Requirements

- Python 3.11+
- Ollama installed with `qwen3:4b` model

## Installation

```bash
# Install dependencies
uv sync

# Ensure Ollama is running with the model
ollama serve &
ollama pull qwen3:4b
```

## Usage

```bash
# Start the application on port 8000
uv run fastapi dev app.py --port 8000

# OR using main.py
uv run python main.py
```

Open http://localhost:8000 to interact with the application.

## Causal Methods Supported

| Method | Use Case |
|--------|----------|
| Difference-in-Differences | Panel data with treatment/control groups |
| Regression Discontinuity | Cutoff-based treatment assignment |
| Instrumental Variables | Endogenous treatment variables |
| Synthetic Control | Single treated unit, multiple controls |
| Propensity Score Matching | Selection on observables |
| Panel Data Models | Unobserved heterogeneity |

## Example Queries

- "I want to estimate the effect of minimum wage increases on employment"
- "How can I analyze the impact of a policy change using difference-in-differences?"
- "Find me data on unemployment rates by state for the past decade"
- "Run a synthetic control analysis for California's tobacco tax policy"
