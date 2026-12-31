"""Command line entry point: python -m bench.run --model qwen --tasks math_gsm8k --langs tr,en"""
import argparse
import asyncio
import json

from . import config
from .runner import TASKS, run_task


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run generation tasks against the served model.")
    parser.add_argument("--model", required=True, choices=sorted(config.MODELS))
    parser.add_argument("--tasks", default=",".join(TASKS), help="comma separated task names")
    parser.add_argument("--langs", default=",".join(config.LANGUAGES))
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="only the first N items (0 = all)")
    parser.add_argument("--tag", default="", help="prefix for output files, e.g. 'seq_'")
    return parser.parse_args()


async def main() -> None:
    arguments = parse_arguments()
    for task_name in arguments.tasks.split(","):
        for lang in arguments.langs.split(","):
            summary = await run_task(
                TASKS[task_name], arguments.model, lang, arguments.concurrency, arguments.limit, arguments.tag
            )
            print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
