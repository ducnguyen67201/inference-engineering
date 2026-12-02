# KV-cache Profiling on Apple Silicon

Run the same decoder-only GPT with the KV cache on and off. Use 32- and 128-token prefixes of one held-out TinyStories example, generate exactly 24 tokens per request, and check that both cache settings return the same greedy token IDs. [Model and training](../../projects/gpt-inference-lab/README.md) · [Profiling notebook](mps_kv_cache_profile.ipynb)

## Results

Nine timed trials per case on an Apple M4 Max with PyTorch MPS. At 128 input tokens, median decode throughput went from **182.9 to 188.7 tokens/s**. Time to first token went from **4.74 to 6.09 ms**. Trial ranges overlap, and first-token latency varied across the two prompt lengths. [Raw timing samples](results/timings.json)

![First-token latency and decode throughput for each prompt length, showing individual trials and labeled medians](results/kv-cache-timing.png)

With the 128-token prompt, the uncached path projected **3,220 positions** after prefill. The cached path projected **23**, one new position per decode step. Each new query still attends to the stored keys and values.

![Token positions entering the query projection at each decode step for 32- and 128-token prompts](results/kv-cache-decode-work.png)

The Metal trace for the 128-token prompt recorded **72 → 49 compute encoder intervals** and **214 → 262 PyTorch copy intervals** with the cache enabled. The counts describe activity during the capture. The notebook inspects operator shapes separately because macOS redacted individual operation names in the exported signposts. [Trace summary](results/trace-summary.json)

### Instruments timeline

Instruments shows the 32-token prompt with the KV cache disabled. The **Metal Application** and **GPU** lanes show encoder timing and GPU activity. The selected **Display** lane shows screen frame timing.

![Metal System Trace in Instruments showing the four KV-cache cases, with the 32-token cache-off run selected and the GPU activity timeline visible](results/metal-system-trace-instruments.png)

## Reproduce

Use the GPT Inference Lab Python environment and register its Jupyter kernel as described in the [project setup](../../projects/gpt-inference-lab/README.md). The training command creates the checkpoints when they are missing. Run both commands from the repository root.

```sh
python projects/gpt-inference-lab/train.py
jupyter notebook profiling/kv-cache/mps_kv_cache_profile.ipynb
```

The notebook displays the checked-in timing samples by default and recomputes the operator shapes with the local checkpoint. Set `REMEASURE_TIMINGS = True` to measure your own device. New timings and charts go into the GPT project's ignored `artifacts/mps-profile/` directory.

### Record a Metal trace

Run the recorder on Apple Silicon with Xcode's Metal System Trace template available.

```sh
python profiling/kv-cache/profile_mps.py
```

Open the printed `.trace` path in Instruments. The recorder writes a timestamped bundle in `projects/gpt-inference-lab/artifacts/mps-profile/`. The checked-in summary gives the counts for all four recorded cases.
