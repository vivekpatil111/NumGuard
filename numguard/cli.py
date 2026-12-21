"""Command-line entry point: `numguard eval|list-tasks|list-models|leaderboard`."""

from __future__ import annotations

import argparse
import glob
import json
import sys

from .registry import list_model_backends, list_tasks
from .report import format_metrics_table, save_result
from .runner import run_eval


def _cmd_eval(args: argparse.Namespace) -> None:
    task_kwargs = {}
    if args.data_path:
        task_kwargs["data_path"] = args.data_path
    if args.hf_dataset:
        task_kwargs["hf_dataset"] = args.hf_dataset
        if args.hf_config:
            task_kwargs["hf_config"] = args.hf_config
        if args.hf_split:
            task_kwargs["hf_split"] = args.hf_split
    if args.num_shots:
        task_kwargs["num_shots"] = args.num_shots

    result = run_eval(
        task_name=args.task,
        model_spec=args.model,
        limit=args.limit,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        task_kwargs=task_kwargs or None,
        progress=not args.no_progress,
        max_workers=args.workers,
    )
    print(format_metrics_table([result.to_dict()]))
    if args.output:
        save_result(result, args.output)
        print(f"\nSaved full results to {args.output}")


def _cmd_list_tasks(_args: argparse.Namespace) -> None:
    for name in list_tasks():
        print(name)


def _cmd_list_models(_args: argparse.Namespace) -> None:
    for name in list_model_backends():
        print(name)


def _cmd_leaderboard(args: argparse.Namespace) -> None:
    paths = [p for pattern in args.files for p in sorted(glob.glob(pattern))]
    if not paths:
        print("No result files matched.", file=sys.stderr)
        sys.exit(1)
    results = [json.loads(open(p).read()) for p in paths]
    print(format_metrics_table(results))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="numguard", description="A small evaluation harness for financial LLMs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Run a model on a task.")
    eval_parser.add_argument("--task", required=True, help="Registered task name, e.g. fin_sentiment")
    eval_parser.add_argument("--model", required=True, help="backend:model_id, e.g. openai:gpt-4o-mini")
    eval_parser.add_argument("--limit", type=int, default=None, help="Max number of examples to evaluate")
    eval_parser.add_argument("--data-path", default=None, help="Path to a JSONL file to override the demo data")
    eval_parser.add_argument("--hf-dataset", default=None, help="Hugging Face dataset repo to load real data from")
    eval_parser.add_argument("--hf-config", default=None, help="Dataset config/subset name, if the dataset has one")
    eval_parser.add_argument("--hf-split", default=None, help="Dataset split, e.g. train/test (task-specific default otherwise)")
    eval_parser.add_argument("--num-shots", type=int, default=0, help="Few-shot exemplars to prepend to each prompt")
    eval_parser.add_argument("--max-tokens", type=int, default=16)
    eval_parser.add_argument("--temperature", type=float, default=0.0)
    eval_parser.add_argument("--output", default=None, help="Where to save the full JSON result")
    eval_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent model calls (threads). Mainly helps API backends; default 1 runs sequentially.",
    )
    eval_parser.add_argument("--no-progress", action="store_true", help="Disable the progress bar")
    eval_parser.set_defaults(func=_cmd_eval)

    list_tasks_parser = subparsers.add_parser("list-tasks", help="List registered tasks.")
    list_tasks_parser.set_defaults(func=_cmd_list_tasks)

    list_models_parser = subparsers.add_parser("list-models", help="List registered model backends.")
    list_models_parser.set_defaults(func=_cmd_list_models)

    leaderboard_parser = subparsers.add_parser("leaderboard", help="Combine saved result files into one table.")
    leaderboard_parser.add_argument("files", nargs="+", help="Result JSON files or glob patterns")
    leaderboard_parser.set_defaults(func=_cmd_leaderboard)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
