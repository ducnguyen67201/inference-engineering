"""Stream three local GPT continuations over one WebSocket comparison."""

import argparse
import asyncio
import json
import logging
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from threading import Event
from time import perf_counter

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.websockets import WebSocketState
from tokenizers.decoders import DecodeStream

from generation import generate
from model import ATTENTION_VARIANTS
from train import DEFAULT_ARTIFACT_DIR, EOS_TOKEN, load_artifacts, metadata_path, select_device

STATIC = Path(__file__).with_name("static")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
BENCHMARK_MODES = {"uncached_serial", "cached_serial", "cached_batch"}
BENCHMARK_PROMPT_TOKENS = 128
logger = logging.getLogger(__name__)


class ComparisonRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    max_new_tokens: int = Field(default=48, ge=1, le=128)
    use_cache: bool = True


class Stopped(Exception):
    """The browser closed this comparison."""


def stream_comparison(models, request, emit, stopped):
    if stopped.is_set():
        return

    _, shared_tokenizer = next(iter(models.values()))
    prompt_ids = shared_tokenizer.encode(request.prompt).ids
    if not prompt_ids:
        emit({"type": "error", "message": "Enter a prompt with at least one token."})
        return

    context_length = min(model.config.context_length for model, _ in models.values())
    if len(prompt_ids) + request.max_new_tokens > context_length:
        emit({
            "type": "error",
            "message": (
                f"The prompt uses {len(prompt_ids)} tokens. "
                f"Keep the prompt and requested output within {context_length} tokens total."
            ),
        })
        return

    for variant, (model, tokenizer) in models.items():
        if stopped.is_set():
            return
        decoder = DecodeStream(skip_special_tokens=True)
        eos_id = tokenizer.token_to_id(EOS_TOKEN)
        token_count = 0
        first_token = None
        emit({"type": "model_started", "variant": variant, "prompt_tokens": len(prompt_ids)})
        started = perf_counter()

        def on_step(step):
            nonlocal token_count, first_token
            if stopped.is_set():
                raise Stopped
            token_id = step[0]
            if token_id is None:
                return

            now = perf_counter()
            token_count += 1
            if first_token is None:
                first_token = now
            elapsed = now - first_token
            emit({
                "type": "token",
                "variant": variant,
                "text": decoder.step(tokenizer, token_id) or "",
                "tokens": token_count,
                "first_token_ms": (first_token - started) * 1000,
                "decode_tokens_per_second": (token_count - 1) / elapsed if elapsed > 0 else None,
            })

        token_ids = generate(
            model, [prompt_ids], request.max_new_tokens,
            use_cache=request.use_cache, eos_id=eos_id, on_step=on_step,
        )[0]
        stopped_at_eos = eos_id is not None and bool(token_ids) and token_ids[-1] == eos_id
        emit({
            "type": "model_done", "variant": variant,
            "finish_reason": "eos" if stopped_at_eos else "token_limit",
        })
    emit({"type": "done"})


def create_app(artifact_dir=DEFAULT_ARTIFACT_DIR, device=None):
    artifact_dir = Path(artifact_dir)

    @asynccontextmanager
    async def lifespan(app):
        app.state.device = str(device or select_device())
        app.state.lock = asyncio.Lock()
        app.state.models = {}
        if (artifact_dir / "tokenizer.json").is_file():
            for variant in ATTENTION_VARIANTS:
                weights = artifact_dir / f"{variant}.safetensors"
                if metadata_path(artifact_dir, variant).is_file() and weights.is_file():
                    app.state.models[variant] = await asyncio.to_thread(
                        load_artifacts, artifact_dir, variant, app.state.device,
                    )
        yield

    app = FastAPI(title="GPT Inference Lab", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        models = app.state.models
        return {
            "ready": len(models) == len(ATTENTION_VARIANTS),
            "device": app.state.device,
            "variants": {variant: variant in models for variant in ATTENTION_VARIANTS},
            "context_length": min((model.config.context_length for model, _ in models.values()), default=None),
        }

    @app.get("/api/benchmark")
    def benchmark():
        try:
            results = json.loads((artifact_dir / "benchmark.json").read_text())
            settings = results["settings"]
            rows = [
                {
                    "variant": row["variant"],
                    "mode": row["mode"],
                    "total_tokens_per_second": row["total_tokens_per_second"],
                }
                for row in results["rows"]
                if row["prompt_tokens"] == BENCHMARK_PROMPT_TOKENS
                and row["variant"] in ATTENTION_VARIANTS and row["mode"] in BENCHMARK_MODES
            ]
            if rows:
                return {
                    "device": results["device"], "prompt_tokens": BENCHMARK_PROMPT_TOKENS,
                    "batch_size": settings["batch_size"], "output_tokens": settings["output_tokens"],
                    "rows": rows,
                }
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    @app.websocket("/ws")
    async def compare(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        host = websocket.url.netloc
        if websocket.url.hostname not in LOOPBACK or (
            origin and origin not in (f"http://{host}", f"https://{host}")
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()

        try:
            try:
                request = ComparisonRequest.model_validate(await websocket.receive_json())
            except (ValidationError, ValueError):
                await websocket.send_json({"type": "error", "message": "Check the prompt and output length."})
                return
            if not request.prompt.strip():
                await websocket.send_json({"type": "error", "message": "Enter a prompt to compare."})
                return
            if len(app.state.models) != len(ATTENTION_VARIANTS):
                await websocket.send_json({"type": "error", "message": "Train all three models and restart the server."})
                return

            events = asyncio.Queue()
            loop = asyncio.get_running_loop()
            stopped = Event()
            emit = partial(loop.call_soon_threadsafe, events.put_nowait)

            def run():
                try:
                    stream_comparison(app.state.models, request, emit, stopped)
                except Stopped:
                    pass
                except Exception:
                    logger.exception("Generation failed")
                    emit({"type": "error", "message": "Generation failed. See the server log."})
                finally:
                    emit(None)

            async with app.state.lock:
                worker = asyncio.create_task(asyncio.to_thread(run))
                try:
                    while (event := await events.get()) is not None:
                        await websocket.send_json(event)
                finally:
                    stopped.set()
                    await worker
        except (WebSocketDisconnect, OSError):
            return
        finally:
            if websocket.application_state is WebSocketState.CONNECTED:
                with suppress(WebSocketDisconnect, OSError):
                    await websocket.close()

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    uvicorn.run(create_app(args.artifacts, args.device), host="127.0.0.1", port=args.port)
