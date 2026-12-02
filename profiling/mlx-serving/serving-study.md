# Prompt caching and concurrent streaming on Apple Silicon

How promptly can a server admit a new request while keeping an existing reply streaming? Both MLX-LM and vLLM Metal served incoming requests mid-stream. On vLLM Metal, a long uncached prompt coincided with a roughly half-second pause in the existing stream.

The tests ran on an Apple M4 Max with 48 GB of unified memory. Both servers used the `mlx-community/Qwen2.5-3B-Instruct-4bit` checkpoint. vLLM Metal uses MLX for model compute and vLLM for scheduling and serving. [vLLM Metal architecture](https://docs.vllm.ai/projects/vllm-metal/en/stable/)

## What the cache does

| Mechanism | Work it saves | Where the effect can show up |
|---|---|---|
| Per-request KV cache | Keeps attention keys and values from tokens already processed in the current request. Each decode step can reuse them. | Lower decode work as the sequence grows. Active KV blocks consume memory. |
| Cross-request prefix caching | Reuses eligible KV blocks when a later request begins with the same token sequence. | Less prompt processing before first text and less prefill work competing with other streams. |

Prefill reads the prompt and fills its KV cache. Decode generates the continuation one step at a time. A scheduler can mix prefill and decode work in a batch, so a long prompt can affect an existing stream even when the two replies are independent. In the cache-disabled runs below, the server still used a per-request KV cache. [vLLM prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [vLLM chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)

## MLX-LM and vLLM Metal both admitted a request mid-stream

The client sent a long request A capped at 320 output tokens. As soon as A's first visible text arrived, it sent B on a separate HTTP stream. Short B had 37 input tokens and a 12-token output cap. Each server received the same prompts over a streaming chat-completion endpoint.

| Server | B send → first text | B first text before A finished |
|---|---:|---:|
| MLX-LM 0.32.2 | 508.93 ms | 1,503.96 ms |
| vLLM Metal 0.34.0 | 39.47 ms | 2,040.79 ms |

These are two single-trial snapshots with different cache histories. MLX-LM reported reusing 36 of B's 37 input tokens, and vLLM Metal's per-request cache count was unavailable. B's first prompt-progress event on MLX-LM arrived about 499 ms after send, consistent with that version's 0.5-second decode-loop budget before the scheduler checks for queued requests again. A server trace would locate the exact admission time. [MLX-LM queue check](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L803-L811) · [Decode loop](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L930-L945)

A separate MLX-LM test sent the same four prompts sequentially and concurrently. Across three pairs, aggregate throughput rose from **123.4 to 320.4 output tokens/s**, while median first-text latency rose from **58.0 to 134.8 ms**. That is the difference between serving more work per second and making each request feel faster. [MLX-LM profiling lab and setup](README.md#throughput-results)

## vLLM Metal showed a repeatable pause with long uncached prompts

Each trial ran A alone, then reran A and sent B when A began streaming. The client timestamped every visible text chunk. It found A's longest inter-chunk gap overlapping B's send-to-completion window, then subtracted the longest gap at the same chunk positions in the A-only run. Positive values mean A paused longer when B joined.

| Prefix setting | B input tokens | Added pause across the three trials | Median added pause | Median B first text |
|---|---:|---|---:|---:|
| Default | 37 | 8.78, 8.73, 9.12 ms | **8.78 ms** | 29.60 ms |
| Default | 1,018 | 482.84, 23.68, 25.50 ms | **25.50 ms** | 51.98 ms |
| Disabled | 37 | 31.59, 31.36, 31.65 ms | **31.59 ms** | 52.21 ms |
| Disabled | 1,018 | 477.86, 474.62, 481.98 ms | **477.86 ms** | 502.65 ms |

![Dot plot of A’s added streaming pause. Long B with prefix caching disabled adds about 478 milliseconds in all three trials. With default caching, one long-B trial is much slower than its two repeats.](assets/vllm-prefix-cache-stream-gaps.png)

B had the same 12-token output cap and produced three tokens with the short prompt and two with the long prompt. With prefix caching disabled, all three long-B trials produced a **484–489 ms** gap in A's stream. Each gap ended just before B's first visible text. The timing is consistent with B's prefill delaying A's decode. The faster repeats under default caching are consistent with prefix reuse, and the exact per-request hit counts remain unknown.

## How to repeat the study

1. Serve the same checkpoint on MLX-LM or vLLM Metal. For the staggered overlap test, use the published [client and setup](README.md#see-a-request-arrive-mid-stream).
2. Record the receive timestamp for each visible SSE text chunk. Run A alone and then A+B as a pair. Keep A's prompt and output cap fixed. Use a short B prompt, then replace it with about 1,000 input tokens while retaining the 12-token output cap.
3. Repeat each condition three times with the same server settings. On vLLM, repeat both prompt lengths with `--disable-prefix-caching` to measure fresh prefill on each trial. Compare matched A gaps and B's time to first text together. [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)

The figures measure text arrival at the client on one machine. A useful follow-up is to lower vLLM's step token budget and see whether smaller prefill chunks improve A's streaming cadence while changing B's time to first text. A scheduler or GPU trace can then attribute the pauses to specific work.
