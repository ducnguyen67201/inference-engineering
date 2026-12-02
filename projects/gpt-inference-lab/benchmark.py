"""Compare serial and batched GPT decoding on fixed-length held-out prompts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch

from generation import generate
from model import ATTENTION_VARIANTS
from train import (
    DEFAULT_ARTIFACT_DIR,
    load_artifacts,
    load_stories,
    metadata_path,
    select_device,
    synchronize,
)


MODES = ("uncached_serial", "cached_serial", "cached_batch")


def held_out_prompts(directory, tokenizer, batch_size, min_tokens):
    metadata = json.loads(metadata_path(directory, "mha").read_text())
    settings = metadata["training"]
    train_stories, train_hash = load_stories("train", settings["train_bytes"], directory / "data")
    val_stories, val_hash = load_stories("valid", settings["validation_bytes"], directory / "data")
    dataset = metadata["dataset"]
    if (train_hash, val_hash) != (dataset["train_sha256"], dataset["validation_sha256"]):
        raise ValueError("The cached dataset samples differ from the ones used to train the models.")

    train_set = set(train_stories)
    prompts, indices = [], []
    for index, story in enumerate(val_stories):
        if story in train_set:
            continue
        ids = tokenizer.encode(story).ids
        if len(ids) >= min_tokens:
            prompts.append(ids)
            indices.append(index)
            if len(prompts) == batch_size:
                return prompts, indices, dataset["revision"]
    raise ValueError("The validation file has too few distinct stories of the requested length.")


def measure(model, prompts, output_tokens, mode, device):
    groups = [prompts] if mode == "cached_batch" else [[prompt] for prompt in prompts]
    outputs, ttft = [], []
    decode_seconds = 0.0
    synchronize(device)
    workload_start = perf_counter()
    for group in groups:
        first_token = None

        def record_first_token(_):
            nonlocal first_token
            if first_token is None:
                synchronize(device)
                first_token = perf_counter()

        started = perf_counter()
        output = generate(
            model, group, output_tokens, use_cache=mode != "uncached_serial",
            on_step=record_first_token,
        )
        synchronize(device)
        ended = perf_counter()
        outputs.extend(output)
        ttft.extend([first_token - started] * len(group))
        decode_seconds += ended - first_token
    end_to_end_seconds = perf_counter() - workload_start
    return {
        "outputs": outputs,
        "ttft_ms": [latency * 1_000 for latency in ttft],
        "total_tokens_per_second": len(prompts) * output_tokens / end_to_end_seconds,
        "decode_tokens_per_second": len(prompts) * (output_tokens - 1) / decode_seconds,
    }


def run_benchmark(
    directory=DEFAULT_ARTIFACT_DIR,
    device=None,
    *,
    prompt_lengths=(32, 128),
    batch_size=4,
    output_tokens=24,
    repeats=3,
):
    """Warm and time all variants, check greedy parity, and write benchmark.json."""
    prompt_lengths = tuple(prompt_lengths)
    if not prompt_lengths or min(prompt_lengths) < 1:
        raise ValueError("Prompt lengths must be positive.")
    if batch_size < 1 or output_tokens < 2 or repeats < 1:
        raise ValueError("Use a positive batch size and repeat count, and at least two output tokens.")

    directory = Path(directory)
    device = select_device(device)
    _, tokenizer = load_artifacts(directory, "mha", "cpu")
    stories, indices, revision = held_out_prompts(
        directory, tokenizer, batch_size, max(prompt_lengths)
    )
    rows = []
    for variant in ATTENTION_VARIANTS:
        model, _ = load_artifacts(directory, variant, device)
        for prompt_tokens in prompt_lengths:
            prompts = [story[:prompt_tokens] for story in stories]
            for mode in MODES:
                measure(model, prompts, output_tokens, mode, device)

            samples = defaultdict(list)
            for repeat in range(repeats):
                # Rotate run order so each method has a turn going first.
                for mode in MODES[repeat % len(MODES):] + MODES[:repeat % len(MODES)]:
                    samples[mode].append(measure(model, prompts, output_tokens, mode, device))

            reference = samples["uncached_serial"][0]["outputs"]
            if any(run["outputs"] != reference for runs in samples.values() for run in runs):
                raise AssertionError(f"{variant} at {prompt_tokens} tokens failed greedy parity.")

            capacity = prompt_tokens + output_tokens
            for mode, runs in samples.items():
                cache_batch_size = {"uncached_serial": 0, "cached_serial": 1, "cached_batch": batch_size}[mode]
                allocated = model.create_cache(cache_batch_size, capacity).nbytes if cache_batch_size else 0
                # Generation samples the last output from the previous position; it never feeds it back.
                used = model.cache_bytes(cache_batch_size, capacity - 1)
                row = {
                    "variant": variant,
                    "mode": mode,
                    "prompt_tokens": prompt_tokens,
                    "requests": batch_size,
                    "ttft_ms": median(latency for run in runs for latency in run["ttft_ms"]),
                    "total_tokens_per_second": median(run["total_tokens_per_second"] for run in runs),
                    "decode_tokens_per_second": median(run["decode_tokens_per_second"] for run in runs),
                    "kv_allocated_bytes": allocated,
                    "kv_used_bytes": used,
                    "cache_batch_size": cache_batch_size,
                    "greedy_parity": True,
                }
                rows.append(row)
                print(
                    f"{variant.upper()} {prompt_tokens:3d} tokens {mode:15s} "
                    f"{row['ttft_ms']:6.1f} ms TTFT · "
                    f"{row['total_tokens_per_second']:6.1f} total and "
                    f"{row['decode_tokens_per_second']:6.1f} decode tokens/s",
                    flush=True,
                )

    report = {
        "device": str(device),
        "settings": {
            "prompt_lengths": list(prompt_lengths),
            "batch_size": batch_size,
            "output_tokens": output_tokens,
            "repeats": repeats,
            "warmup_runs_per_mode": 1,
            "sampling": "greedy with a fixed token count",
            "dataset": "roneneldan/TinyStories",
            "dataset_revision": revision,
            "validation_story_indices": indices,
            "dtype": str(model.token_embedding.weight.dtype),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_cpu_threads": torch.get_num_threads(),
            "ttft": "Median per request from invocation to first output token",
            "total_throughput": "Median aggregate output tokens per second from start to end of workload",
            "decode_throughput": "Median aggregate tokens per second after first output, excluding prefill intervals",
            "kv_allocated": "Preallocated key and value tensor bytes for the peak active batch per mode",
            "kv_used": "Analytical key and value bytes for computed positions at the peak active batch",
        },
        "rows": rows,
    }
    (directory / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    arguments = parser.parse_args()
    run_benchmark(arguments.artifacts, arguments.device)
