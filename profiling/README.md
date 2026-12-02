# Inference Profiling

Experiments that connect measured inference performance to the work carried out on the device.

| Experiment | Model and device | What it measures |
|---|---|---|
| [MLX serving](mlx-serving/README.md) | 4-bit Qwen2.5-3B-Instruct on Apple M4 Max | Throughput under concurrent load and time to first text when a request arrives mid-stream. |
| [KV-cache decoding](kv-cache/README.md) | GPT Inference Lab MHA on Apple M4 Max | First-token latency, decode throughput, attention shapes, and Metal trace activity with the cache on and off. |
