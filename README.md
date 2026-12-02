# Inference Engineering

Working demos and reproducible benchmarks for model inference, from streaming token generation and KV-cache management to real-time image recognition.

[Inference profiling experiments](profiling/README.md)

<a name="featured-project"></a>

## Featured projects

<!-- Add new featured projects at the top of this section. -->

### KV-cache profiling — Metal System Trace

Inspect the same decoder-only GPT with KV caching on and off on an Apple M4 Max. The lab compares first-token latency, decode throughput, and GPU work for 32- and 128-token prompts. The Instruments screenshot shows the 32-token, cache-off run.

![Xcode Instruments Metal System Trace showing GPU activity for the 32-token prompt with KV caching disabled](profiling/kv-cache/results/metal-system-trace-instruments.png)

[Profiling results and trace setup](profiling/kv-cache/README.md) · [Profiling notebook](profiling/kv-cache/mps_kv_cache_profile.ipynb)

### GPT Inference Lab — Transformer serving and benchmarks

Train three decoder-only Transformers with roughly 2 million parameters each on TinyStories. Stream their continuations from the same prompt over a WebSocket and compare multi-head, grouped-query, and multi-query attention. The benchmark checks that greedy output agrees across uncached, cached, and batched decoding within each model.

On an Apple M4 Max, cached decoding in batches of four delivered about **3.8× the aggregate throughput** of cached serial decoding with 128 input tokens and 24 generated tokens per request. Multi-query attention used **one-eighth of the KV cache memory** of multi-head attention at the same batch size and context length.

![GPT Inference Lab showing three generated continuations side by side with first-token latency and decode rates](projects/gpt-inference-lab/assets/first-inference.png)

[Setup and benchmark results](projects/gpt-inference-lab/README.md) · [Training and evaluation notebook](projects/gpt-inference-lab/gpt_inference_lab.ipynb) · [Batch decoding implementation](projects/gpt-inference-lab/generation.py)

### Attention Lab — visualizing self-attention in 3D

Build and train a single attention head from PyTorch tensors. The notebook works through query–key multiplication and shows how learned attention changes a token's representation. In the synthetic “Alice took seven books” example, attention from **books** to **seven** rises from **25.0% to 97.7%**.

![Two 3D plots showing how the representation for books shifts toward its target after attention training](projects/attention-lab/assets/attention-3d.png)

[Attention walkthrough and runnable notebook](projects/attention-lab/attention-lab.ipynb)

### Sequence Lab — streaming text generation with an RNN

Train a 2.29 million-parameter recurrent language model on 12,000 public dialogues. Use the WebSocket demo to compare six decoding strategies, including greedy, beam search, top-k, top-p, and min-p. The notebook tracks held-out loss and examines where the model loses coherence across turns.

![Sequence Lab showing a streamed conversation and decoding controls](projects/tiny-llm-chat/assets/sequence-lab-demo.png)

[Setup and evaluation](projects/tiny-llm-chat/README.md) · [Training notebook](projects/tiny-llm-chat/tiny_llm_chat.ipynb)

### MNIST Check Scanner — real-time handwritten amount recognition

A LeNet-style CNN reads the handwritten amount on a moving simulated check. The demo displays the recognized amount, the digit crop sent to the model, class probabilities, and convolution feature maps. The CNN reached **98.61% accuracy on 10,000 held-out MNIST digits**. Five simulated checks were also verified during playback.

![A simulated check passing the scan guide with the recognized amount, digit probabilities, and CNN feature maps](projects/mnist-digit-recognition/assets/check-scanner-demo.jpg)

[Setup and media attribution](projects/mnist-digit-recognition/README.md) · [Training notebook](projects/mnist-digit-recognition/mnist-digit-recognition.ipynb) · [Scanner video](projects/mnist-digit-recognition/assets/check-scanner.mp4)

<a name="projects"></a>

## Supporting experiments

| Project | What it demonstrates |
|---|---|
| [PyTorch Device Timing and Checkpointing](projects/chapter-5-computation/README.md) | Measure matrix multiplication and host-to-device transfers, compare CPU and GPU predictions, and resume Adam training from a checkpoint. |
| [Brain MRI Classification](projects/brain-tumor-classification/README.md) | Compare two softmax implementations, evaluate on held-out patients, and measure how reduced image resolution affects slice-level predictions. |
| [Ames Housing Price Regression](projects/housing-price-regression/README.md) | Compare manual and built-in linear regression, use a held-out test split, and study the effect of L2 regularization. |
