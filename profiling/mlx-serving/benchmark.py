"""Compare one-at-a-time and four-way streaming on a local MLX-LM server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from stream_client import MODEL, WARMUP_PROMPT, measure_request


PROMPTS = (
    "Explain how a Transformer reuses a KV cache during text generation in one short paragraph.",
    "Explain what time to first token measures in an LLM server in one short paragraph.",
    "Explain why batching can improve total LLM serving throughput in one short paragraph.",
    "Explain how a text prompt becomes token IDs in one short paragraph.",
)


def measure_workload(send, concurrency):
    started = perf_counter()
    if concurrency == 1:
        requests = [send(prompt) for prompt in PROMPTS]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            requests = list(executor.map(send, PROMPTS))
    elapsed = perf_counter() - started
    output_tokens = sum(result.output_tokens for result in requests)
    return {
        "concurrency": concurrency,
        "wall_seconds": elapsed,
        "output_tokens": output_tokens,
        "aggregate_tokens_per_second": output_tokens / elapsed,
        "median_first_text_ms": median(result.first_text_ms for result in requests),
        "median_total_ms": median(result.total_ms for result in requests),
        "requests": [asdict(result) for result in requests],
    }


def print_workload(workload):
    print(f"Concurrency {workload['concurrency']} · {workload['wall_seconds']:.2f} s wall time · "
          f"{workload['aggregate_tokens_per_second']:.1f} aggregate tok/s", flush=True)
    print(f"  {'Request':>7} {'First text (ms)':>15} {'Total (ms)':>12} "
          f"{'Input':>6} {'Output':>6} {'Cached input':>12}")
    for index, request in enumerate(workload["requests"], 1):
        cached = request["cached_prompt_tokens"]
        print(f"  {index:>7} {request['first_text_ms']:>15.1f} {request['total_ms']:>12.1f} "
              f"{request['prompt_tokens']:>6} {request['output_tokens']:>6} "
              f"{str(cached) if cached is not None else '—':>12}")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1, help="Number of paired comparisons")
    parser.add_argument("--timeout", type=float, default=60, help="Socket timeout in seconds")
    parser.add_argument("--output", type=Path, help="Path for the raw JSON results")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--repeats, --max-tokens, and --timeout must be positive")

    endpoint = args.base_url.rstrip("/") + "/v1/chat/completions"
    send = partial(measure_request, endpoint=endpoint, model=args.model,
                   max_tokens=args.max_tokens, timeout=args.timeout)
    timestamp = datetime.now(timezone.utc)
    print(f"Warming up {args.model} at {endpoint}", flush=True)
    runs = []
    try:
        send(WARMUP_PROMPT)
        for trial in range(1, args.repeats + 1):
            print(f"Trial {trial}/{args.repeats}", flush=True)
            for concurrency in (1, len(PROMPTS)):
                workload = measure_workload(send, concurrency)
                print_workload(workload)
                runs.append({"trial": trial, **workload})
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed at {endpoint}: {error}\n")

    print("Medians across workload runs")
    for concurrency in (1, len(PROMPTS)):
        rows = [run for run in runs if run["concurrency"] == concurrency]
        rate = median(row["aggregate_tokens_per_second"] for row in rows)
        first = median(row["median_first_text_ms"] for row in rows)
        total = median(row["median_total_ms"] for row in rows)
        print(f"  {concurrency} at a time · {rate:.1f} aggregate tok/s · "
              f"{first:.1f} ms first text · {total:.1f} ms per request")

    output = args.output or (
        Path(__file__).resolve().parent / "results" / f"{timestamp:%Y%m%dT%H%M%S%fZ}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "started_at_utc": timestamp.isoformat(),
        "model": args.model,
        "endpoint": endpoint,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "warmup_requests": 1,
        "runs": runs,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
