"""Make and measure an MLX-LM streaming HTTP request."""

from dataclasses import dataclass
import json
from time import perf_counter
from urllib.request import Request, urlopen


MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
WARMUP_PROMPT = "Describe how a bicycle moves when someone pedals."


@dataclass(frozen=True)
class RequestResult:
    prompt: str
    first_text_ms: float
    total_ms: float
    prompt_tokens: int
    output_tokens: int
    cached_prompt_tokens: int | None
    finish_reason: str | None
    output_text: str


def measure_request(prompt, *, endpoint, model, max_tokens, timeout, record=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    first_text = None
    finished = None
    usage = None
    finish_reason = None
    text_parts = []

    started = perf_counter()
    if record is not None:
        record("sent", started, body)
    with urlopen(request, timeout=timeout) as response:
        for line in response:
            # MLX can send prefill progress as SSE comments.
            if not line.startswith(b"data:"):
                if record is not None and line.startswith(b": keepalive"):
                    record("prompt_progress", perf_counter(), line.decode().strip())
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                finished = perf_counter()
                if record is not None:
                    record("finished", finished, "[DONE]")
                break

            chunk = json.loads(event)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
                if record is not None:
                    record("usage", perf_counter(), usage)
            for choice in chunk.get("choices", []):
                content = choice.get("delta", {}).get("content") or ""
                if first_text is None and content.strip():
                    first_text = perf_counter()
                    if record is not None:
                        record("first_text", first_text, chunk)
                text_parts.append(content)
                finish_reason = choice.get("finish_reason") or finish_reason

    if finished is None or first_text is None or not usage:
        raise RuntimeError("Expected streamed text, final token usage, and a [DONE] marker.")
    return RequestResult(
        prompt=prompt,
        first_text_ms=1_000 * (first_text - started),
        total_ms=1_000 * (finished - started),
        prompt_tokens=usage["prompt_tokens"],
        output_tokens=usage["completion_tokens"],
        cached_prompt_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        finish_reason=finish_reason,
        output_text="".join(text_parts),
    )
