# Sequence Lab

Train a small PyTorch recurrent language model from scratch on public English dialogue, then use it in a browser chat. The notebook connects the byte-level BPE tokenizer, overlapping training windows, and token-by-token generation from D2L Chapter 8.

![Sequence Lab shows off-topic replies during a multi-turn greedy decoding test](assets/sequence-lab-demo.png)

The screenshot captures an actual multi-turn chat. The model mixes unrelated fragments into its replies, even with greedy decoding. This Chapter 8 demo uses a 2.29 million-parameter vanilla RNN with two tanh recurrent layers. It illustrates how model capacity and context affect generation quality.

## Run the notebook and chat

Use Python 3.11 or newer. From this project directory, create the environment and open the notebook.

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter notebook tiny_llm_chat.ipynb
~~~

The notebook shows the corpus mix, training results, and saved decoder outputs. It downloads the pinned dialogue data on first use. Set **RETRAIN** to **True** in the setup cell to train from new random weights. Set **RECOMPUTE_EVAL** to **True** in the evaluation cell to recalculate the baseline comparison and generation probes.

Start the WebSocket server in another terminal from this folder.

~~~bash
.venv/bin/python serve.py
~~~

Open [the local chat](http://127.0.0.1:8766/) and start a fresh conversation with **yo**. The decoder picker offers greedy, beam search, full sampling, top-k, top-p, and min-p. Beam search shows its best reply after search finishes. Greedy decoding and the sampling methods emit text as tokens become readable. **Stop** cuts off a running reply.

You can also run training and evaluation with **train.py** and **evaluate.py**. Use **--device cpu** to force CPU execution. Without an explicit device, the code checks CUDA, Apple MPS, then CPU. GPT-2 runs during reference evaluation.

## What the model learns from

The corpus combines a bounded subset of **SmolSmolTalk** for general instruction and dialogue with **Everyday Conversations** for social exchanges. The loader reads their pinned Parquet shards, filters for short alternating user and assistant turns, and keeps the source test sets separate from training. Both datasets are synthetic English and Apache-2.0 licensed. [SmolSmolTalk dataset card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) · [Everyday Conversations dataset card](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)

- **Tokenizer.** Byte-level BPE learns merges from training text. The saved vocabulary maps byte sequences to the IDs used by the RNN. All 256 byte values remain representable.
- **Training.** Neighboring windows share context tokens. A mask scores assistant tokens and end-of-turn markers, including each overlapping target once. The model has an embedding, stacked tanh recurrent layers, and a vocabulary projection.
- **Inference.** The RNN reads the prompt into its hidden state, advances that state for each generated token, and reconstructs it from recent tokens when the context budget fills. The WebSocket delivers decoded text fragments to the browser.

## Evaluate the result

The [notebook](tiny_llm_chat.ipynb) shows assistant-token perplexity on held-out conversations during training and compares the RNN and GPT-2 on identical plain-text UTF-8 documents. Each model uses its own tokenizer, so compare **bits per byte** across models. The saved results also include the earlier classroom RNN. Recomputing that row requires its checkpoint, which can be passed to the evaluator with **--baseline-checkpoint**.

The decoder comparison fixes the model and runs fresh prompts across decoding methods. Look at the actual replies to greetings, questions, and creative prompts alongside their repetition and variation scores. The small RNN can still lose context or supply irrelevant or inaccurate answers.

### Saved run

The public-data RNN has 2,290,176 parameters. It trained for 6,000 steps on MPS and reached 32.28 assistant-token perplexity on held-out dialogues.

| Model | Bits per byte on the same held-out text |
| --- | ---: |
| Classroom RNN | 6.134 |
| Public-data RNN | 1.747 |
| GPT-2 (124M) | 0.895 |

The WebSocket chat returned a greeting for six fresh runs of **yo** with min-p and the browser's default temperature of 0.55. It still gave an unrelated reply to **what are you talking about** and missed the topic in the science and cooking probes. The saved decoder comparison holds sampling temperature at 0.8 across methods.

[Training statistics and corpus manifest](artifacts/training.json) · [Saved model replies and comparison](artifacts/evaluation.json) · [GPT-2 model card](https://huggingface.co/openai-community/gpt2)
