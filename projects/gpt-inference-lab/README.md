# GPT Inference Lab

Train three small decoder-only Transformers, compare their KV memory and decode throughput, and stream continuations side by side over a local WebSocket.

## Run it

Use Python 3.10 or later. PyTorch selects CUDA, Apple MPS, or CPU automatically. The commands run from this project directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name gpt-inference-lab --display-name "Python (GPT Inference Lab)"
jupyter notebook gpt_inference_lab.ipynb
```

The [notebook](gpt_inference_lab.ipynb) walks through Q/K/V shapes, byte-level BPE, training, cached-logit parity, batched generation, and the benchmark. Its training cell reuses compatible checkpoints in `artifacts/`. You can run the same workflow from a terminal.

```sh
python train.py
python benchmark.py
python serve.py
```

Open [GPT Inference Lab](http://127.0.0.1:8767) to stream all three models from the same prompt. Each pane shows time to first token and decode tokens/s. The cache toggle runs the same generation with or without KV reuse. The displayed contexts support up to 256 prompt and output tokens combined.

## Model and training

Each block uses pre-RMSNorm, causal scaled dot-product attention, RoPE, a GELU feed-forward network, and two residual additions. The input embedding also serves as the output projection. The original Transformer used post-LayerNorm and sinusoidal positional encoding. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [D2L Chapter 11](https://d2l.ai/chapter_transformers/gpt.html)

The three variants share a 192-wide, four-layer design, eight query heads, a learned 2,048-entry byte-level BPE tokenizer, and the same sampled token windows. The KV projections determine the difference in parameter count. Training fits the next token with cross-entropy, AdamW, learning-rate warmup and decay, and gradient clipping. [MHA](https://arxiv.org/abs/1706.03762) · [GQA](https://arxiv.org/abs/2305.13245) · [MQA](https://arxiv.org/abs/1911.02150)

The training sample contains 15,261 TinyStories records. The separate validation sample contains 1,293 records after exact duplicate removal. Each run processes 2,867,200 sampled token positions across 1,400 steps. These checkpoints are base language models for story continuation. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Dataset files](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)

| Model | KV heads | Parameters | Held-out perplexity | Training time on M4 Max |
|---|---:|---:|---:|---:|
| MHA | 8 | 2,164,416 | 13.05 | 20.6 s |
| GQA | 2 | 1,943,232 | 13.30 | 19.2 s |
| MQA | 1 | 1,906,368 | 13.73 | 18.9 s |

Training times measure the synchronized optimizer loop. The validation score comes from a fixed sample of held-out windows shared by all three models.

## Decode benchmark

The benchmark runs four held-out prefixes at 32 and 128 tokens. It generates exactly 24 tokens per request with greedy decoding and checks equality across all three modes within each model. Every mode warms up first, then runs three timed repeats with device synchronization. Serial modes process the four requests one at a time. Batched mode advances all four requests together.

`artifacts/benchmark.json` records first-token latency, aggregate end-to-end tokens/s including prefill, decode-only tokens/s, and key/value bytes. The executed notebook recorded the following medians on the M4 Max with 128-token prompts.

| Model | Uncached serial tok/s | Cached serial tok/s | Cached batch tok/s | Batch KV allocation |
|---|---:|---:|---:|---:|
| MHA | 184.6 | 188.0 | 718.9 | 3.56 MiB |
| GQA | 182.3 | 188.6 | 717.6 | 0.89 MiB |
| MQA | 177.5 | 187.9 | 706.8 | 0.45 MiB |

The cache sizes follow the expected 8:2:1 ratio. Throughput varies with runtime conditions and the workload.

The separate profiling notebook runs this project's MHA checkpoint with caching on and off. It compares time to first token, decode throughput, and GPU activity. [KV-cache profiling experiment](../../profiling/kv-cache/README.md)

## GPT-2 data and the scale of 3B

GPT-2 trained on WebText, about 40 GB from over 8 million web documents. TinyStories lets this project train three models locally and run repeated experiments in minutes. [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

For an illustrative 3-billion-parameter model trained from scratch at 20 tokens per parameter, the 60-billion-token run costs roughly `6 × 3B × 60B = 1.08 × 10²¹` FLOPs. That is about 125 days at 100 sustained TFLOP/s, or 3.4 years at 10. These are throughput scenarios. FP32 parameters, gradients, and two Adam states would occupy 48 GB (44.7 GiB) before activations. [Chinchilla paper](https://arxiv.org/abs/2203.15556)
