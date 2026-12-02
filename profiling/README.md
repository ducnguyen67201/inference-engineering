# Inference Profiling

Experiments that connect measured inference performance to the work carried out on the device.

| Experiment | Model and device | What it measures |
|---|---|---|
| [KV-cache decoding](kv-cache/README.md) | GPT Inference Lab MHA on Apple M4 Max | First-token latency, decode throughput, attention shapes, and Metal trace activity with the cache on and off. |
