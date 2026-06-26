# Multi-Modal Evidence Review — Solution

Two-stage VLM pipeline with a deterministic rule engine for damage claim verification.

## Architecture

```
claims.csv
    │
    ├── claim_parser.py      Stage 0: extract claimed issue + part (LLM, text only)
    │
    ├── vision_agent.py      Stage 1: pure visual analysis (LLM + images, no claim context)
    │
    ├── rules_engine.py      Deterministic rules: wrong object, prompt injection,
    │                        user history risk, evidence requirements
    │
    └── decision_engine.py   Stage 2: final decision (LLM, claim vs vision + constraints)
```

**Key design principle:** Stage 1 vision analysis runs with no knowledge of the claim,
preventing confirmation bias. The rule engine then enforces hard business constraints
that the Stage 2 model cannot override.

## Setup

```bash
cd /path/to/hackerrank-orchestrate-june26
pip install -r code/requirements.txt
```

Create a `.env` file in the repo root (or export the variable):

```bash
OPENROUTER_API_KEY=sk-or-...
```

Optionally override the model (default is `google/gemma-4-31b-it:free`):

```bash
OPENAI_MODEL=google/gemma-4-31b-it:free
```

## Run (test predictions)

```bash
python code/main.py
```

Reads `dataset/claims.csv`, writes `output.csv` to the repo root.

## Run (evaluation)

```bash
python code/evaluation/main.py
```

Runs all three strategies (A, B, C) on `dataset/sample_claims.csv` and writes
`code/evaluation/evaluation_report.md` with per-field accuracy, confusion matrices,
and an operational cost analysis.

## File layout

```
code/
├── main.py               Main entry point
├── requirements.txt      openai, Pillow, python-dotenv
├── README.md             This file
├── data_loader.py        CSV + image loading utilities
├── claim_parser.py       LLM-based claim intent extraction
├── vision_agent.py       Stage 1 VLM + Pillow image validation
├── rules_engine.py       Deterministic business rules
├── decision_engine.py    Stage 2 VLM + output validation
└── evaluation/
    ├── main.py           Three-strategy evaluation script
    └── evaluation_report.md  (generated after running evaluation)
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | required | OpenRouter API key |
| `OPENAI_MODEL` | `google/gemma-4-31b-it:free` | Any OpenRouter model string |
| `CALL_DELAY` | `0.3` | Seconds between API calls |
