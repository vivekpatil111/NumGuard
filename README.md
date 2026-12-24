# NumGuard

[![CI](https://github.com/vivekpatil111/NumGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/vivekpatil111/NumGuard/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A small, pluggable evaluation harness for LLMs on financial tasks.**

NumGuard runs a model over a financial dataset, parses its answers, and scores
them. It covers sentiment classification, headline-driven price direction, and
short-answer QA, using OpenAI, Anthropic, or local Hugging Face models.

- **Runs with zero setup.** Every task has built-in demo data, and the `echo` backend needs no API key.
- **Real datasets.** Load them from the Hugging Face Hub, or bring your own JSONL.
- **Light.** The base install depends only on `tqdm`; metrics are pure Python.
- **Inspectable.** Saved results include every prompt, raw output, prediction, and gold answer.
- **Extensible.** Add a task or model backend with one decorated class.

**Contents:** [Quick start](#quick-start) · [Tasks](#tasks) · [Model backends](#model-backends) · [Datasets](#datasets) · [CLI options](#cli-options) · [Results](#results) · [Python API](#python-api) · [Extending](#extending-numguard) · [Limitations](#limitations) · [Development](#development)

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/vivekpatil111/NumGuard.git
cd NumGuard
pip install -e .

# No API key needed: the echo backend always answers "positive"
numguard eval --task fin_sentiment --model echo:positive
```

```text
task          | model         | accuracy | f1_macro | mcc    | support
--------------+---------------+----------+----------+--------+--------
fin_sentiment | echo:positive | 0.4000   | 0.1905   | 0.0000 | 10
```

A constant answer gets 40% accuracy on the demo data but an MCC of 0, which is
why NumGuard reports more than accuracy.

To evaluate a real model, install its extra and set its API key:

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY="your-key"

numguard eval --task fin_sentiment --model openai:gpt-4o-mini --output results/sentiment.json
```

## Tasks

| Task | What the model does | Metrics | Max shots |
| --- | --- | --- | --- |
| `fin_sentiment` | Labels a statement `positive`, `negative`, or `neutral` | Accuracy, macro-F1, MCC | 3 |
| `headline_direction` | Predicts whether a headline moves the stock `up` or `down` | Accuracy, macro-F1, MCC | 2 |
| `fin_qa` | Answers a question from a context passage | Exact match, token-F1 | 2 |

`support` in the output is the number of examples scored.

**Few-shot prompting:** `--num-shots N` prepends N fixed examples to each prompt.
They are kept separate from the demo data. Asking for more than the task's
maximum raises an error.

## Model backends

Models are written as `backend:model_id`.

| Backend | Example | Install | Needs |
| --- | --- | --- | --- |
| OpenAI | `openai:gpt-4o-mini` | `pip install -e ".[openai]"` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-sonnet-4-6` | `pip install -e ".[anthropic]"` | `ANTHROPIC_API_KEY` |
| Hugging Face (local) | `hf:org/model-name` | `pip install -e ".[hf]"` | Runs on CPU by default |
| Echo (testing) | `echo:positive` | Included | Nothing |

> [!NOTE]
> NumGuard sends `temperature=0` and a 16-token limit by default. Claude 4.7 and
> later models reject any temperature other than 1, and Claude 5 models also count
> thinking towards the token limit. For those, pass `--temperature 1` and a much
> larger limit, such as `--max-tokens 2048`.

## Datasets

The built-in demo sets have only 4 to 10 examples. Use them to check your setup,
not to compare models.

### Hugging Face Hub

Install the loader with `pip install -e ".[data]"`, then pass `--hf-dataset`:

| Task | Supported dataset | Default split |
| --- | --- | --- |
| `fin_sentiment` | [`FinanceInc/auditor_sentiment`](https://huggingface.co/datasets/FinanceInc/auditor_sentiment) | `test` |
| `headline_direction` | [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | `validation` |
| `fin_qa` | [`virattt/financial-qa-10K`](https://huggingface.co/datasets/virattt/financial-qa-10K) | `train` |

```bash
numguard eval --task fin_sentiment --model openai:gpt-4o-mini \
    --hf-dataset FinanceInc/auditor_sentiment --limit 100 --workers 8

# Answers in this dataset are full sentences, so raise the token limit
numguard eval --task fin_qa --model openai:gpt-4o-mini \
    --hf-dataset virattt/financial-qa-10K --limit 100 --max-tokens 128
```

For `headline_direction`, Bullish becomes `up`, Bearish becomes `down`, and
Neutral rows are dropped. The labels are therefore tweet sentiment, not actual
price moves.

Datasets with other column names or label values need the
[Python API](#python-api), where you can set fields such as `text_field` and `label_map`.

### Your own data

Pass a JSONL file (one object per line) with `--data-path`:

| Task | Line format |
| --- | --- |
| `fin_sentiment` | `{"text": "...", "label": "positive"}` |
| `headline_direction` | `{"headline": "...", "label": "up"}` |
| `fin_qa` | `{"context": "...", "question": "...", "answer": "..."}` |

```bash
numguard eval --task fin_sentiment --model echo:positive \
    --data-path examples/data/fin_sentiment_sample.jsonl
```

If both are given, `--data-path` takes priority over `--hf-dataset`.

## CLI options

| Command | Purpose |
| --- | --- |
| `numguard eval` | Run a model on a task |
| `numguard leaderboard FILES...` | Combine saved results into one table |
| `numguard list-tasks` | List available tasks |
| `numguard list-models` | List available backends |

Options for `numguard eval`:

| Option | Default | Description |
| --- | --- | --- |
| `--task` | required | Task name |
| `--model` | required | `backend:model_id` |
| `--limit` | all | Maximum number of examples |
| `--data-path` | none | Your own JSONL file |
| `--hf-dataset` | none | Hugging Face dataset to load |
| `--hf-config` | none | Dataset config name |
| `--hf-split` | per task | Dataset split |
| `--num-shots` | `0` | Few-shot examples per prompt |
| `--max-tokens` | `16` | Output token limit per call |
| `--temperature` | `0.0` | Sampling temperature |
| `--workers` | `1` | Concurrent model calls; mainly speeds up API backends |
| `--output` | none | Save the full result as JSON |
| `--no-progress` | off | Hide the progress bar |

Records keep the dataset order regardless of `--workers`.

## Results

`--output` saves the metrics along with a record for every example:

```json
{
  "task": "fin_sentiment",
  "model": "echo:positive",
  "num_examples": 10,
  "metrics": {"accuracy": 0.4, "f1_macro": 0.1905, "mcc": 0.0, "support": 10},
  "records": [
    {
      "id": "fin_sentiment-0",
      "prompt": "Classify the sentiment of ...",
      "raw_output": "positive",
      "prediction": "positive",
      "gold": "positive"
    }
  ]
}
```

Compare saved runs side by side (rows follow file order, not score):

```bash
numguard leaderboard results/*.json
```

## Python API

```python
from numguard.runner import run_eval

result = run_eval(
    "fin_sentiment",
    "echo:positive",
    task_kwargs={"num_shots": 2},
    max_workers=4,
)

print(result.metrics)
mistakes = [r for r in result.records if r["prediction"] != r["gold"]]
```

`task_kwargs` go to the task's constructor (for example `hf_dataset`,
`text_field`, `label_map`), and `model_kwargs` to the backend's (for example
`{"device": "cuda"}` for `hf`).

## Extending NumGuard

**Add a task** in `numguard/tasks/`:

```python
from ..metrics import classification_report
from ..registry import register_task
from .base import Example, Task


@register_task("my_task")
class MyTask(Task):
    name = "my_task"

    def load_examples(self, limit=None):
        examples = [Example(id="1", inputs={"text": "Profits doubled."}, gold="good")]
        return examples[:limit]

    def build_prompt(self, example):
        return f"Is this good or bad news? {example.inputs['text']}"

    def parse_prediction(self, example, raw_output):
        return raw_output.strip().lower()

    def compute_metrics(self, golds, preds):
        return classification_report(golds, preds)
```

The CLI also passes `data_path`, `hf_dataset`, or `num_shots` to the constructor
when those options are used, so accept the ones you want to support.

**Add a backend** in `numguard/models/`:

```python
from ..registry import register_model_backend
from .base import ModelBackend


@register_model_backend("my_backend")
class MyBackend(ModelBackend):
    def generate(self, prompt, max_tokens=64, temperature=0.0):
        ...  # call self.model_id and return its text
```

Finally, import the new module in that folder's `__init__.py` to register it.
With `--workers` above 1, `generate` is called from several threads.

## Limitations

- **Label parsing is simple.** It looks for label words anywhere in the output, so
  "not positive" is read as `positive`. Check `raw_output` when scores look odd.
- **No retries or checkpoints.** One failed model call ends the run without saving results.
- **`hf` prompts are plain text.** No chat template is applied, which may lower
  scores for instruction-tuned models.

## Development

```bash
pip install -e ".[dev]"
pytest
```

CI runs the tests on Python 3.10, 3.11, and 3.12.

```text
numguard/
├── cli.py         # Command-line interface
├── runner.py      # Runs a model on a task
├── registry.py    # Task and backend lookup by name
├── metrics.py     # Accuracy, macro-F1, MCC
├── prompting.py   # Few-shot prompt assembly
├── report.py      # Saves results, formats tables
├── tasks/         # Built-in tasks
└── models/        # Built-in backends
```

## License

[MIT](LICENSE)
