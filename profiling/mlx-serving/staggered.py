"""Send a short MLX request when a longer request starts streaming."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from stream_client import MODEL, WARMUP_PROMPT, measure_request


LONG_PROMPT = (
    "Write a numbered list of 25 practical ways to improve a local LLM server. "
    "Give two sentences per item and continue through all 25."
)
SHORT_PROMPT = "Reply with exactly one word: Ready."
SHORT_TOKEN_LIMIT = 12


def measure_staggered(send, long_token_limit):
    origin = perf_counter()
    events = {"A": [], "B": []}
    short_request = None

    def record_event(label, name, seconds, payload):
        events[label].append({
            "event": name,
            "at_ms": 1_000 * (seconds - origin),
            "payload": payload,
        })

    with ThreadPoolExecutor(max_workers=1) as executor:
        def record_a(name, seconds, payload):
            nonlocal short_request
            record_event("A", name, seconds, payload)
            if name == "first_text":
                short_request = executor.submit(
                    send, SHORT_PROMPT, max_tokens=SHORT_TOKEN_LIMIT,
                    record=partial(record_event, "B"),
                )

        # Keep reading A on the current thread while the worker reads B.
        long_result = send(LONG_PROMPT, record=record_a)
        short_result = short_request.result()

    requests = []
    for label, result, token_limit in (
        ("A", long_result, long_token_limit),
        ("B", short_result, SHORT_TOKEN_LIMIT),
    ):
        timeline = {event["event"]: event["at_ms"] for event in events[label]
                    if event["event"] in ("sent", "first_text", "finished")}
        requests.append({
            "label": label,
            "requested_max_tokens": token_limit,
            "timeline_ms": timeline,
            "events": events[label],
            **asdict(result),
        })

    a_finished = requests[0]["timeline_ms"]["finished"]
    b_first_text = requests[1]["timeline_ms"]["first_text"]
    lead_ms = a_finished - b_first_text
    return {
        "requests": requests,
        "b_first_before_a_finished": lead_ms > 0,
        "b_first_to_a_finish_ms": lead_ms,
    }


def print_staggered(run):
    print(f"{'Request':>7} {'Sent (ms)':>12} {'First text (ms)':>16} "
          f"{'Finished (ms)':>15} {'Output tokens':>14}")
    for request in run["requests"]:
        timeline = request["timeline_ms"]
        print(f"{request['label']:>7} {timeline['sent']:>12.1f} {timeline['first_text']:>16.1f} "
              f"{timeline['finished']:>15.1f} {request['output_tokens']:>14}")
    lead_ms = run["b_first_to_a_finish_ms"]
    print(f"B first text arrived {abs(lead_ms):.1f} ms "
          f"{'before' if lead_ms > 0 else 'after'} A finished.")


def write_transcript(report, output):
    lines = [
        "# Staggered request and response",
        "",
        f"`POST {report['endpoint']}`",
        "",
        "Timestamps use one client clock per trial, starting just before A is sent. "
        "The first visible text on A's stream triggers B's HTTP request.",
    ]
    for run in report["runs"]:
        lines.extend(["", f"## Trial {run['trial']}"])
        for request in run["requests"]:
            sent, *received = request["events"]
            lines.extend([
                "",
                f"### Request {request['label']}",
                "",
                f"**Input sent at {sent['at_ms']:.1f} ms**",
                "",
                "```json",
                json.dumps(sent["payload"], indent=2, ensure_ascii=False),
                "```",
                "",
                "**Selected server events**",
                "",
                "```text",
            ])
            for event in received:
                payload = event["payload"]
                if event["event"] == "first_text":
                    delta = payload["choices"][0]["delta"]
                    wire_text = f"first data delta: {json.dumps(delta, ensure_ascii=False)}"
                elif event["event"] == "usage":
                    wire_text = f"usage: {json.dumps(payload, ensure_ascii=False)}"
                elif event["event"] == "finished":
                    wire_text = "data: [DONE]"
                else:
                    wire_text = payload
                lines.append(f"{event['at_ms']:8.1f} ms  {wire_text}")
            lines.extend(["```", "", f"**Full output · {request['output_tokens']} tokens**", ""])
            lines.extend(f"    {line}" for line in request["output_text"].splitlines())
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=320, help="Output cap for request A")
    parser.add_argument("--repeats", type=int, default=1, help="Number of staggered pairs")
    parser.add_argument("--timeout", type=float, default=60, help="Socket timeout in seconds")
    parser.add_argument("--output", type=Path, help="Path for the raw JSON results")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--repeats, --max-tokens, and --timeout must be positive")
    try:
        from plot_timeline import save_timeline
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("Run with a Python environment that includes Matplotlib")

    endpoint = args.base_url.rstrip("/") + "/v1/chat/completions"
    send = partial(measure_request, endpoint=endpoint, model=args.model,
                   max_tokens=args.max_tokens, timeout=args.timeout)
    started = datetime.now(timezone.utc)
    runs = []
    print(f"Warming up {args.model} at {endpoint}", flush=True)
    try:
        send(WARMUP_PROMPT)
        for trial in range(1, args.repeats + 1):
            print(f"Trial {trial}/{args.repeats}", flush=True)
            run = measure_staggered(send, args.max_tokens)
            print_staggered(run)
            runs.append({"trial": trial, **run})
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Experiment failed at {endpoint}: {error}\n")

    output = args.output or (
        Path(__file__).resolve().parent / "results" / f"{started:%Y%m%dT%H%M%S%fZ}-staggered.json"
    )
    report = {
        "mode": "staggered",
        "started_at_utc": started.isoformat(),
        "model": args.model,
        "endpoint": endpoint,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "warmup_requests": 1,
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Results saved to {output.resolve()}")
    transcript = output.with_name(f"{output.stem}-requests.md")
    write_transcript(report, transcript)
    print(f"Request transcript saved to {transcript.resolve()}")
    for run in runs:
        suffix = f"-{run['trial']}" if args.repeats > 1 else ""
        chart = output.with_name(f"{output.stem}-timeline{suffix}.png")
        save_timeline(run, chart)
        print(f"Timeline saved to {chart.resolve()}")


if __name__ == "__main__":
    main()
