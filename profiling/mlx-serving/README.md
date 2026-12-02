# Local MLX Serving Experiments

Measure how a local language model server handles concurrent and staggered requests. Both experiments send HTTP requests to MLX-LM and read Server-Sent Events (SSE) with the same [streaming client](stream_client.py).

| Script | Experiment |
|---|---|
| [benchmark.py](benchmark.py) | Measure throughput and latency for four prompts sent sequentially and then together. |
| [staggered.py](staggered.py) | Send a short request as soon as a long request starts streaming and inspect the overlap. |

## Start MLX-LM

On Apple Silicon, install MLX-LM in an active Python environment. Run the server in one terminal and leave it open while you run either experiment in another.

```sh
python -m pip install mlx-lm
mlx_lm.server \
  --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --host 127.0.0.1 --port 8080
```

## Compare one-at-a-time and concurrent requests

From the repository root, use Python 3.10 or later.

```sh
python3 profiling/mlx-serving/benchmark.py
```

`--repeats 3` runs the pair three times. `--max-tokens 64` is the default output cap. The script uses the Python standard library and sends one warm-up request before measurement. It prints each request's measurements and saves a timestamped JSON file under `profiling/mlx-serving/results/`. Each JSON row includes the prompt and full response text.

| Metric | Measurement |
|---|---|
| First text (ms) | Time from sending the request to receiving its first non-whitespace text chunk |
| Total (ms) | Time from sending the request until `[DONE]` |
| Input and output | Server-reported prompt and completion token counts from the final streaming usage event |
| Cached input | The server's count of prompt tokens reused from a previous request, when reported |
| Aggregate tok/s | All four requests' output tokens divided by elapsed wall time for the workload |

Check **Cached input** before comparing. Repeated prompts can reuse KV state across requests and change first-text latency.

## Isolate concurrent serving

Start a second local server on port 8081. This disables the cache shared across requests. The model still uses a per-request KV cache during decoding.

```sh
source .venv/bin/activate
mlx_lm.server \
  --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --host 127.0.0.1 --port 8081 --prompt-cache-size 0
```

In another terminal, run this from the repository root.

```sh
python3 profiling/mlx-serving/benchmark.py --base-url http://127.0.0.1:8081 --repeats 3
```

Compare the workload throughput and the request latencies together. Higher aggregate throughput can coincide with a longer wait for each request.

### Throughput results

On an Apple M4 Max with MLX-LM 0.32.2 and 4-bit Qwen2.5-3B-Instruct, both workloads produced **235 tokens**. The table shows medians across three paired trials with cross-request prompt caching disabled.

| Workload | Aggregate output tok/s | First text | Time per request |
|---|---:|---:|---:|
| One at a time | 123.4 | 58.0 ms | 502.1 ms |
| Four together | 320.4 | 134.8 ms | 732.4 ms |

Serving four together delivered **2.6× the aggregate throughput** while increasing the typical wait for each request.

## See a request arrive mid-stream

With MLX-LM running on port 8080, run the staggered experiment from the repository root in a Python environment with Matplotlib.

```sh
python -m pip install matplotlib
python profiling/mlx-serving/staggered.py
```

Request A asks for a long response and defaults to a 320-token cap. The first visible text on A's stream triggers a separate POST for B, which asks for a short answer with a 12-token cap. A keeps reading while B runs. Override A's cap with `--max-tokens` or repeat the pair with `--repeats`.

The PNG plots both streams on the same clock. A request is marked **sent** just before the HTTP call. **First text** is the first non-whitespace `delta.content` chunk. **Finished** is when the client receives `[DONE]`. Compare B's first text with A's finish to see whether the streams overlapped. The chart measures events as the client receives them. Exact GPU batch membership requires a scheduler-side trace.

Open the matching `-requests.md` file to read the input, stream milestones, and full output for each request. The input is the JSON POST body. Prompt progress appears as `: keepalive` comments when the server emits them. Generated text arrives in `data:` events under `delta.content`. The final usage event contains the token counts, and `[DONE]` ends the stream.

The matching JSON retains the captured events for each request in `runs[].requests[].events` and the reconstructed text in `output_text`.

### How B gets triggered

[The streaming client](stream_client.py) reads each SSE line from A's HTTP response. The first non-whitespace `delta.content` triggers `record("first_text", ...)`. For A, `record` is bound to `record_a`, which logs the event and calls `executor.submit(...)` to send B on a worker thread. The main thread keeps reading A. After A finishes, `short_request.result()` collects B's response. [Experiment code](staggered.py)

### Staggered run on Apple M4 Max

| Request | Sent | First text | Finished | Output tokens |
|---|---:|---:|---:|---:|
| A · long reply | 0.1 ms | 19.4 ms | 2,032.4 ms | 320 |
| B · short reply | 19.6 ms | 528.5 ms | 550.7 ms | 3 |

![Shared client timeline showing B sent when A starts streaming and B finishing while A is still streaming](assets/staggered-timeline.png)

B started streaming **1.50 seconds before A finished**. Its own wait for first text was **508.9 ms** from its send time. The first B prompt-progress event arrived about **499 ms** after B was sent. That timing lines up with the MLX-LM decode loop's **0.5-second polling budget** for a local server. The timeline captures what the clients received. Server-side queue timestamps would pinpoint the admission delay. [MLX-LM time budget](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L305-L325) · [MLX-LM decode loop](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L865-L872)
