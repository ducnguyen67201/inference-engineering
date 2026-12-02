"""Record named KV-cache cases in one Instruments Metal System Trace."""

import argparse
from datetime import datetime
from pathlib import Path
import select
import signal
import subprocess
import sys
from threading import Event
from uuid import uuid4

import torch

# The inference helpers live with the model, two levels above this lab.
GPT_PROJECT_DIR = Path(__file__).resolve().parents[2] / "projects" / "gpt-inference-lab"
sys.path.insert(0, str(GPT_PROJECT_DIR))

from benchmark import held_out_prompts
from generation import generate
from train import DEFAULT_ARTIFACT_DIR, load_artifacts, synchronize

PROMPT_LENGTHS = (32, 128)
OUTPUT_TOKENS = 24
PROFILE_DIRECTORY = DEFAULT_ARTIFACT_DIR / "mps-profile"


def run_case(prompt_length, cache):
    """Warm up the exact inference path before recording MPS operation signposts."""
    model, tokenizer = load_artifacts(DEFAULT_ARTIFACT_DIR, "mha", "mps")
    stories, _, _ = held_out_prompts(DEFAULT_ARTIFACT_DIR, tokenizer, 1, max(PROMPT_LENGTHS))
    prompt = stories[0][:prompt_length]
    generate(model, [prompt], OUTPUT_TOKENS, use_cache=cache)
    synchronize("mps")

    start = Event()
    signal.signal(signal.SIGUSR1, lambda *_: start.set())
    print("ready", flush=True)
    if not start.wait(timeout=15):
        raise TimeoutError("Instruments did not start recording.")

    with torch.mps.profiler.profile(mode="interval", wait_until_completed=False):
        generate(model, [prompt], OUTPUT_TOKENS, use_cache=cache)
        synchronize("mps")


def record_case(command, prompt_length, cache):
    worker_command = [
        sys.executable, str(Path(__file__).resolve()),
        "--case", str(prompt_length), cache,
    ]
    notification = f"com.gpt-inference-lab.capture.{uuid4().hex}"
    with subprocess.Popen(worker_command, stdout=subprocess.PIPE, text=True) as worker:
        try:
            ready, _, _ = select.select([worker.stdout], [], [], 15)
            if not ready or worker.stdout.readline().strip() != "ready":
                raise RuntimeError("The profiling worker did not finish its warmup.")

            command.extend([
                "--notify-tracing-started", notification, "--attach", str(worker.pid),
            ])
            with (
                subprocess.Popen(["notifyutil", "-q", "-1", notification]) as notice,
                subprocess.Popen(command) as recording,
            ):
                try:
                    notice.wait(timeout=10)
                    worker.send_signal(signal.SIGUSR1)
                    if worker.wait(timeout=10) != 0:
                        raise RuntimeError("The profiling workload failed.")
                    status = recording.wait(timeout=40)
                    if status != 0:
                        raise subprocess.CalledProcessError(status, command)
                finally:
                    for process in (notice, recording):
                        if process.poll() is None:
                            process.terminate()
        finally:
            if worker.poll() is None:
                worker.terminate()


def record_trace(output, prompt_lengths=PROMPT_LENGTHS):
    """Save paired cache-off and cache-on runs as an Instruments trace bundle."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("This capture requires PyTorch's Apple MPS backend.")
    output = Path(output).resolve()
    if output.suffix != ".trace" or output.exists():
        raise ValueError("Choose a new output path with the .trace extension.")
    output.parent.mkdir(parents=True, exist_ok=True)
    for prompt_length in prompt_lengths:
        for cache in ("off", "on"):
            command = [
                "xcrun", "xctrace", "record",
                "--run-name", f"{prompt_length} tokens, cache {cache}",
                "--output", str(output),
                "--time-limit", "8s", "--no-prompt",
            ]
            if output.exists():
                command.append("--append-run")
            else:
                command.extend(["--template", "Metal System Trace", "--instrument", "os_signpost"])
            record_case(command, prompt_length, cache)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Path to a new .trace bundle")
    parser.add_argument("--prompt-length", type=int, choices=PROMPT_LENGTHS, action="append")
    parser.add_argument("--case", nargs=2, metavar=("PROMPT_LENGTH", "CACHE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        prompt_length, cache = args.case
        run_case(int(prompt_length), cache == "on")
        return
    output = args.output or PROFILE_DIRECTORY / f"mha-kv-cache-{datetime.now():%Y%m%d-%H%M%S}.trace"
    print(f"Saved {record_trace(output, args.prompt_length or PROMPT_LENGTHS)}")


if __name__ == "__main__":
    main()
