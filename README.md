# NumGuard

[![CI](https://github.com/vivekpatil111/NumGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/vivekpatil111/NumGuard/actions/workflows/ci.yml)

A small, pluggable evaluation harness for testing LLMs on financial NLP and
prediction tasks: sentiment classification, headline-driven price direction,
and short-answer financial QA — against any model backend (OpenAI, Anthropic,
a local Hugging Face model, or a deterministic test double).

## Install

```bash
git clone https://github.com/vivekpatil111/NumGuard.git
cd NumGuard
pip install -e .
```

Model backends are optional extras, so the base install stays light:

```bash
pip install -e ".[openai]"      # OpenAI backend
pip install -e ".[anthropic]"   # Anthropic backend
pip install -e ".[hf]"          # local Hugging Face models (torch + transformers)
pip install -e ".[data]"        # load real datasets from the Hugging Face Hub
pip install -e ".[dev]"         # pytest, for running the test suite
```

## Quick start

```bash
# See what's available
numguard list-tasks
numguard list-models

# Run a model on a task (OpenAI backend shown; needs OPENAI_API_KEY)
numguard eval --task fin_sentiment --model openai:gpt-4o-mini --limit 10 --output results/sentiment.json

# No API key? Try the deterministic echo backend, useful for smoke-testing the harness itself
numguard eval --task headline_direction --model echo:up --limit 5

# Few-shot: prepend built-in exemplars to every prompt
numguard eval --task fin_sentiment --model openai:gpt-4o-mini --num-shots 2 --limit 10

# Combine saved runs into one table
numguard leaderboard results/*.json
```

## Tasks

| Task | Name | What it measures |
| --- | --- | --- |
| Financial sentiment | `fin_sentiment` | 3-way classification: positive / negative / neutral |
| Headline direction | `headline_direction` | Binary: does the headline imply the stock goes up or down |
| Financial QA | `fin_qa` | Short-answer extraction from a context passage, scored by exact match and token-F1 |

Each task ships with a small built-in demo dataset so it runs with zero setup.
For real evaluation, either:

- point it at a Hugging Face dataset with `--hf-dataset` (each task has a
  recommended default, shown below), or
- point it at your own data with `--data-path your_data.jsonl` (one JSON object
  per line; see each task's module under `numguard/tasks/` for the expected fields).

```bash
pip install -e ".[data]"

# fin_sentiment <- FinanceInc/auditor_sentiment (negative/neutral/positive)
numguard eval --task fin_sentiment --model openai:gpt-4o-mini \
    --hf-dataset FinanceInc/auditor_sentiment --limit 100

# headline_direction <- zeroshot/twitter-financial-news-sentiment
# (Bullish/Bearish mapped to up/down; Neutral rows are dropped)
numguard eval --task headline_direction --model openai:gpt-4o-mini \
    --hf-dataset zeroshot/twitter-financial-news-sentiment --limit 100

# fin_qa <- virattt/financial-qa-10K (10-K filing question/context/answer triples)
numguard eval --task fin_qa --model openai:gpt-4o-mini \
    --hf-dataset virattt/financial-qa-10K --limit 100
```

`--hf-config` and `--hf-split` are also available to point at a different config
or split of the same dataset, or of a different one entirely (field names can be
overridden from Python; see each task's constructor).

## Few-shot prompting

Pass `--num-shots N` to prepend N fixed demonstration examples to every prompt,
before the item being scored. Each task ships its own small, original set of
exemplars (`FEW_SHOT_EXAMPLES` in its module), kept separate from both the demo
data and any real dataset, so a shot is never also the item being evaluated:

| Task | Max `--num-shots` |
| --- | --- |
| `fin_sentiment` | 3 |
| `headline_direction` | 2 |
| `fin_qa` | 2 |

`--num-shots 0` (the default) is plain zero-shot prompting. Requesting more
shots than a task has exemplars raises a clear error rather than silently
truncating.

## Parallel evaluation

`--workers N` runs N model calls concurrently (threads), instead of one example
at a time:

```bash
numguard eval --task fin_sentiment --model openai:gpt-4o-mini --limit 200 --workers 8
```

This mainly speeds up I/O-bound backends (OpenAI, Anthropic), where most of the
time is spent waiting on the network rather than on local computation. Results
are unaffected by `--workers`: records always come back in the same order as
`--workers 1`, and the metrics are identical. The default, `--workers 1`, runs
sequentially.

## Model backends

| Backend | Spec example | Notes |
| --- | --- | --- |
| OpenAI | `openai:gpt-4o-mini` | Needs `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-sonnet-5-5` | Needs `ANTHROPIC_API_KEY` |
| Local Hugging Face | `hf:org/model-name` | Runs on-device; `hf` extra required |
| Echo (test double) | `echo:<label>` | Always returns `<label>`, no network — for tests/CI |

## Architecture

- `numguard/tasks/base.py` — `Task` interface: load examples, build a prompt,
  parse the model's output, and score a run.
- `numguard/models/base.py` — `ModelBackend` interface: one `generate(prompt)` method.
- `numguard/registry.py` — name → class lookup, so new tasks/backends register
  themselves with a decorator and the CLI picks them up automatically.
- `numguard/runner.py` — wires a task and a backend together and collects results.
- `numguard/metrics.py` — accuracy, macro-F1, and multiclass MCC, implemented
  in pure Python (no sklearn/numpy dependency).

## Adding a new task

```python
from numguard.registry import register_task
from numguard.tasks.base import Example, Task

@register_task("my_task")
class MyTask(Task):
    name = "my_task"

    def load_examples(self, limit=None):
        ...  # return list[Example]

    def build_prompt(self, example):
        ...  # return str

    def parse_prediction(self, example, raw_output):
        ...  # return the predicted label/value

    def compute_metrics(self, golds, preds):
        ...  # return dict[str, float]
```

Import the module once (e.g. from `numguard/tasks/__init__.py`) and it shows
up in `numguard list-tasks`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
