"""Measure Qwen prefill and cached decode on MLX, with optional Instruments markers."""

import argparse
import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler


MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-{bits}bit"
PROMPT_TOKENS = 128
PROMPT = (
    "A lighthouse keeper walked along the shore at dawn. "
    "She checked the tide, listened to the gulls, and wrote a note in her journal. "
) * 8
ANSWER_CHECKS = (
    ("What is 12 + 7? Reply with only the number.", "19"),
    ("The label on the box is ORCHID. Reply with only the label.", "ORCHID"),
)


@dataclass(frozen=True)
class Trial:
    prefill_ms: float
    decode_ms: float
    prompt_positions: int
    final_positions: int
    first_token_id: int
    last_token_id: int


def load_signposts(path):
    library = ctypes.CDLL(str(path.resolve()))
    library.qwen_signpost_begin.argtypes = [ctypes.c_bool]
    library.qwen_signpost_begin.restype = ctypes.c_uint64
    library.qwen_signpost_end.argtypes = [ctypes.c_bool, ctypes.c_uint64]
    library.qwen_signpost_end.restype = None
    return library


@contextmanager
def signpost(library, *, prefill):
    if library is None:
        yield
        return
    interval = library.qwen_signpost_begin(prefill)
    try:
        yield
    finally:
        library.qwen_signpost_end(prefill, interval)


def prefill_then_decode(model, prompt_ids, decode_steps, library=None):
    cache = make_prompt_cache(model)
    with signpost(library, prefill=True):
        start = perf_counter()
        first_logits = model(prompt_ids, cache=cache)[:, -1, :]
        # Finish the logits and KV writes before closing the signpost.
        mx.eval(first_logits, [layer.state for layer in cache])
        prefill_ms = (perf_counter() - start) * 1_000
    prompt_positions = cache[0].offset

    # The prompt forward pass already produced the scores for output token 1.
    first_token = mx.argmax(first_logits, axis=-1)[:, None]
    mx.eval(first_token)
    current_token = first_token

    with signpost(library, prefill=False):
        start = perf_counter()
        # Both variants do the same number of steps, even if one predicts EOS early.
        for _ in range(decode_steps):
            logits = model(current_token, cache=cache)[:, -1, :]
            current_token = mx.argmax(logits, axis=-1)[:, None]
            mx.eval(current_token, [layer.state for layer in cache])
        decode_ms = (perf_counter() - start) * 1_000

    return Trial(
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        prompt_positions=prompt_positions,
        final_positions=cache[0].offset,
        first_token_id=first_token.item(),
        last_token_id=current_token.item(),
    )


def check_answers(model, tokenizer):
    print("Answer checks (exact match after trimming whitespace)")
    sampler = make_sampler(temp=0)
    for question, expected in ANSWER_CHECKS:
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
        )
        answer = generate(
            model, tokenizer, prompt=prompt_ids, max_tokens=16, sampler=sampler
        ).strip()
        result = "PASS" if answer == expected else "DIFF"
        print(f"{result} | {question} | expected {expected!r} | got {answer!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signposts", type=Path, help="Path to the Instruments signpost library")
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4, help="Qwen weight precision")
    parser.add_argument("--output-tokens", type=int, default=2, help="Fixed number of output tokens")
    parser.add_argument("--repeats", type=int, default=1, help="Number of measured trials")
    parser.add_argument(
        "--check-answers", action="store_true", help="Run two short answer checks after timing"
    )
    args = parser.parse_args()
    if args.output_tokens < 2 or args.repeats < 1:
        parser.error("Use at least two output tokens and at least one measured trial")
    library = load_signposts(args.signposts) if args.signposts else None

    mx.set_default_device(mx.gpu)
    model_id = MODEL_ID.format(bits=args.bits)
    try:
        model_path = Path(snapshot_download(model_id, local_files_only=True))
    except LocalEntryNotFoundError:
        parser.error(f"Download {model_id} before recording: .venv/bin/hf download {model_id}")
    print(f"Loading cached {model_id} @ {model_path.name}", flush=True)
    weight_bytes = sum(path.stat().st_size for path in model_path.glob("*.safetensors"))
    model, tokenizer = load(model_path)
    token_ids = tokenizer.encode(PROMPT, add_special_tokens=False)[:PROMPT_TOKENS]
    if len(token_ids) != PROMPT_TOKENS:
        raise ValueError(f"Expected {PROMPT_TOKENS} prompt tokens, got {len(token_ids)}")
    prompt_ids = mx.array([token_ids], dtype=mx.int32)
    mx.eval(prompt_ids)
    decode_steps = args.output_tokens - 1

    print("Warming up twice with a fresh KV cache each time", flush=True)
    for _ in range(2):
        prefill_then_decode(model, prompt_ids, decode_steps)

    mx.reset_peak_memory()
    trials = []
    for number in range(1, args.repeats + 1):
        trial = prefill_then_decode(model, prompt_ids, decode_steps, library)
        trials.append(trial)
        print(
            f"Trial {number}/{args.repeats} | Prefill {trial.prefill_ms:.3f} ms"
            f" | Decode {trial.decode_ms:.3f} ms"
        )

    prefill_ms = median(trial.prefill_ms for trial in trials)
    decode_ms = median(trial.decode_ms for trial in trials)
    decode_rate = 1_000 * decode_steps / decode_ms
    weight_gib = weight_bytes / 2**30
    peak_gib = mx.get_peak_memory() / 2**30
    print(f"{args.bits}-bit | Weight files {weight_gib:.3f} GiB | Peak MLX memory {peak_gib:.3f} GiB")
    print(f"Median prefill | {PROMPT_TOKENS} input tokens | {prefill_ms:.3f} ms")
    print(f"Median decode  | {decode_steps} steps | {decode_ms:.3f} ms | {decode_rate:.2f} tok/s")
    print(f"Layer 0 KV positions | 0 -> {trial.prompt_positions} -> {trial.final_positions}")
    print(f"First and last greedy token IDs | {trial.first_token_id} -> {trial.last_token_id}")

    if args.check_answers:
        check_answers(model, tokenizer)


if __name__ == "__main__":
    main()
