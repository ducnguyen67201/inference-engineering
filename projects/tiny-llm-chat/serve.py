"""Serve the trained Sequence Lab RNN over a local WebSocket."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import secrets
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
import uvicorn

from tiny_lm import ARTIFACT_DIR, GenerationConfig, load_model, select_device, stream_generate

STATIC = Path(__file__).parent / "static"
CONTEXT_WINDOW = 256
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
logger = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, Field(min_length=1, max_length=4096)]


class GenerateRequest(BaseModel):
    type: Literal["generate"]
    messages: Annotated[list[Message], Field(min_length=1, max_length=40)]
    method: Literal["greedy", "beam", "sample", "top-k", "top-p", "min-p"] = "min-p"
    temperature: Annotated[float, Field(ge=0.1, le=2.0)] = 0.8
    max_new_tokens: Annotated[int, Field(ge=1, le=160)] = 64


def create_app(checkpoint=ARTIFACT_DIR / "rnn.safetensors", device=None):
    checkpoint = Path(checkpoint)

    @asynccontextmanager
    async def lifespan(app):
        app.state.resources = None
        app.state.training_dialogues = None
        app.state.lock = asyncio.Lock()
        app.state.device = str(device or select_device())
        if checkpoint.is_file():
            app.state.resources = await asyncio.to_thread(load_model, app.state.device, checkpoint)
            training = json.loads(checkpoint.with_name("training.json").read_text())
            if training.get("data"):
                app.state.training_dialogues = training["train_dialogues"]
        yield

    app = FastAPI(title="Sequence Lab", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        return {
            "ready": app.state.resources is not None,
            "model": "Sequence Lab RNN",
            "device": app.state.device,
            "context_window": CONTEXT_WINDOW,
            "checkpoint": checkpoint.name,
            "training_dialogues": app.state.training_dialogues,
        }

    async def reply(websocket, request, stop):
        try:
            start = perf_counter()
            first_token_ms = None
            config = GenerationConfig(
                method=request.method, temperature=request.temperature,
                max_new_tokens=request.max_new_tokens, context_window=CONTEXT_WINDOW,
                seed=secrets.randbits(32),
            )
            messages = [message.model_dump() for message in request.messages]
            async with app.state.lock:
                if stop.is_set():
                    await websocket.send_json({"type": "done", "finish_reason": "stopped", "tokens": 0})
                    return
                model, tokenizer = app.state.resources
                events = stream_generate(model, tokenizer, messages, config, stop.is_set)
                while (event := await asyncio.to_thread(next, events, None)) is not None:
                    if event.kind == "delta":
                        if first_token_ms is None:
                            first_token_ms = (perf_counter() - start) * 1000
                        if not stop.is_set():
                            await websocket.send_json({"type": "delta", "text": event.text})
                    else:
                        await websocket.send_json({
                            "type": "done",
                            "finish_reason": "stopped" if stop.is_set() else event.finish_reason,
                            "tokens": len(event.token_ids),
                            "seconds": perf_counter() - start,
                            "first_token_ms": first_token_ms,
                            "window_rebuilds": event.window_rebuilds,
                        })
        except (WebSocketDisconnect, OSError):
            stop.set()
        except Exception:
            logger.exception("Generation failed")
            if not stop.is_set():
                await websocket.send_json({"type": "error", "message": "Generation failed. Check the server log."})

    @app.websocket("/ws")
    async def chat(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        if websocket.url.hostname not in LOOPBACK or (
            origin and (
                urlsplit(origin).hostname not in LOOPBACK
                or urlsplit(origin).port != websocket.url.port
            )
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        generation = None
        stop = Event()
        try:
            while True:
                try:
                    payload = await websocket.receive_json()
                except ValueError:
                    await websocket.send_json({"type": "error", "message": "Expected a JSON request."})
                    continue
                if isinstance(payload, dict) and payload.get("type") == "stop":
                    stop.set()
                    continue
                if generation is not None and not generation.done():
                    await websocket.send_json({"type": "error", "message": "A reply is already generating."})
                    continue
                if app.state.resources is None:
                    await websocket.send_json({"type": "error", "message": "Train the model before starting chat."})
                    continue
                try:
                    request = GenerateRequest.model_validate(payload)
                except ValidationError:
                    await websocket.send_json({"type": "error", "message": "Check messages and decoding settings."})
                    continue
                if request.messages[-1].role != "user" or not request.messages[-1].content.strip():
                    await websocket.send_json({"type": "error", "message": "Enter a user message first."})
                    continue
                stop = Event()
                generation = asyncio.create_task(reply(websocket, request, stop))
        except WebSocketDisconnect:
            pass
        finally:
            stop.set()
            if generation is not None:
                await asyncio.gather(generation, return_exceptions=True)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACT_DIR / "rnn.safetensors")
    args = parser.parse_args()
    uvicorn.run(create_app(args.checkpoint, args.device), host="127.0.0.1", port=args.port)
