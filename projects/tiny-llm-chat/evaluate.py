"""Evaluate held-out text and decoding strategies with the trained RNN."""
from collections import defaultdict
from dataclasses import replace
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from data import EVALUATION_PROMPTS, load_dialogues, sliding_windows
from tiny_lm import (
    ARTIFACT_DIR, GPT2_MODEL, GPT2_REVISION, METHODS, GenerationConfig,
    format_chat, generate, load_model, select_device,
)


def benchmark_texts(validation):
    """Identical plain-text documents for both models, including role labels."""
    return [
        "\n".join(f"User: {user}\nAssistant: {assistant}" for user, assistant in dialogue)
        for dialogue in validation
    ]


@torch.inference_mode()
def score_texts(name, texts, encode, start_id, predict, device, context=1024):
    total_nll, tokens, bytes_count = 0.0, 0, 0
    for text in texts:
        target_ids = encode(text)
        sequence = [start_id, *target_ids]
        for x, y in sliding_windows(sequence, sequence, context, context // 2):
            inputs = torch.tensor([x[:-1]], device=device)
            labels = torch.tensor(y[1:], device=device)
            logits = predict(inputs).float().flatten(0, 1)
            total_nll += F.cross_entropy(logits, labels, reduction="sum").item()
        tokens += len(target_ids)
        bytes_count += len(text.encode("utf-8"))
    return {
        "model": name, "tokens": tokens, "bytes": bytes_count,
        "mean_nll": total_nll / tokens, "perplexity": math.exp(total_nll / tokens),
        "bits_per_byte": total_nll / math.log(2) / bytes_count,
    }


def distinct_3(ids):
    spans = list(zip(ids, ids[1:], ids[2:]))
    return len(set(spans)) / len(spans) if spans else None


def evaluate_decoders(model, tokenizer, training):
    seeds = (7, 19, 31)
    config = GenerationConfig(temperature=0.8, max_new_tokens=48)
    training_replies = {answer.strip().casefold() for dialog in training for _, answer in dialog}
    examples, rows = [], []
    for method in METHODS:
        by_prompt = defaultdict(set)
        method_examples = []
        for prompt in EVALUATION_PROMPTS:
            for seed in seeds:
                out = generate(
                    model, tokenizer, [{"role": "user", "content": prompt}],
                    replace(config, method=method, seed=seed),
                )
                normalized = out.text.strip().casefold()
                by_prompt[prompt].add(normalized)
                method_examples.append({
                    "method": method, "prompt": prompt, "seed": seed, "text": out.text,
                    "tokens": len(out.token_ids), "distinct_3": distinct_3(out.token_ids),
                    "mean_logprob": out.mean_logprob, "finish_reason": out.finish_reason,
                    "exact_training_reply": normalized in training_replies,
                })
        trigrams = [e["distinct_3"] for e in method_examples if e["distinct_3"] is not None]
        logprobs = [e["mean_logprob"] for e in method_examples if e["mean_logprob"] is not None]
        rows.append({
            "method": method, "mean_logprob": mean(logprobs) if logprobs else None,
            "distinct_3": mean(trigrams) if trigrams else None,
            "self_diversity": mean(len(outputs) / len(seeds) for outputs in by_prompt.values()),
            "training_exact_match_rate": mean(e["exact_training_reply"] for e in method_examples),
            "examples": len(method_examples),
        })
        examples.extend(method_examples)
    return rows, examples


@torch.inference_mode()
def prompt_sensitivity(model, tokenizer, validation, device):
    """Score early answer tokens after the correct prompt and after a shuffled prompt."""
    pairs = [dialogue[0] for dialogue in validation]
    early_tokens = 16
    correct_loss, shuffled_loss, count = 0.0, 0.0, 0
    for index, (prompt, answer) in enumerate(pairs):
        target = tokenizer.encode(answer)[:early_tokens]
        if not target:
            continue
        shuffled = pairs[(index + len(pairs) // 2) % len(pairs)][0]
        for is_matched, question in ((True, prompt), (False, shuffled)):
            prefix = format_chat(tokenizer, [{"role": "user", "content": question}])
            inputs = torch.tensor([prefix + target[:-1]], device=device)
            labels = torch.tensor(target, device=device)
            logits, _ = model(inputs)
            loss = F.cross_entropy(logits[0, -len(target):].float(), labels, reduction="sum").item()
            if is_matched:
                correct_loss += loss
            else:
                shuffled_loss += loss
        count += len(target)
    return {"scored_tokens": count, "max_answer_tokens": early_tokens,
            "matched_nll": correct_loss / count, "shuffled_nll": shuffled_loss / count}


def compare_chat(model, tokenizer):
    settings = GenerationConfig(method="min-p", temperature=0.8, max_new_tokens=48, seed=7)
    first_message = {"role": "user", "content": "yo"}
    first = generate(model, tokenizer, [first_message], settings).text
    followup = generate(model, tokenizer, [
        first_message, {"role": "assistant", "content": first},
        {"role": "user", "content": "what are you talking about"},
    ], settings).text
    complaint = generate(model, tokenizer, [
        first_message,
        {"role": "assistant", "content": "Vanishing gradients get smaller as they travel back, making distant patterns harder to learn."},
        {"role": "user", "content": "what are you talking about"},
    ], settings).text
    return {"first": first, "followup": followup, "screenshot_context": complaint}


def run_evaluation(output_dir=ARTIFACT_DIR, device=None, baseline_checkpoint=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(output_dir)
    device = torch.device(device or select_device())
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, tokenizer = load_model(device, output_dir / "rnn.safetensors")
    run = json.loads((output_dir / "training.json").read_text())
    config = run["config"]
    training, validation, _ = load_dialogues(
        config.get("train_limit", 12000), config.get("validation_limit", 160), config["seed"]
    )
    texts = benchmark_texts(validation)
    rnn = score_texts("Public-data RNN", texts, tokenizer.encode,
                      tokenizer.control_ids["<bos>"], lambda ids: model(ids)[0], device)
    gpt_tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    gpt = AutoModelForCausalLM.from_pretrained(
        GPT2_MODEL, revision=GPT2_REVISION, use_safetensors=True
    ).to(device).eval()
    baseline = score_texts("GPT-2 (124M)", texts,
                           lambda text: gpt_tokenizer.encode(text, add_special_tokens=False),
                           gpt_tokenizer.eos_token_id,
                           lambda ids: gpt(ids, use_cache=False).logits, device)
    del gpt
    decoders, examples = evaluate_decoders(model, tokenizer, training)
    rows = [rnn, baseline]
    comparison = compare_chat(model, tokenizer)
    old_chat = None
    if baseline_checkpoint is not None:
        old, old_tokenizer = load_model(device, baseline_checkpoint)
        rows.insert(0, score_texts("Classroom RNN", texts, old_tokenizer.encode,
                                  old_tokenizer.control_ids["<bos>"], lambda ids: old(ids)[0], device))
        old_chat = compare_chat(old, old_tokenizer)
    report = {
        "benchmark": "Identical UTF-8 plain-text held-out dialogue transcripts, including roles and user prompts",
        "token_perplexity_note": "Token vocabularies differ. Compare bits per byte across models.",
        "decoder_settings": {
            "temperature": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.05,
            "beam_size": 3, "max_new_tokens": 48, "seeds": [7, 19, 31],
        },
        "perplexity": rows, "decoders": decoders, "examples": examples,
        "greeting_followup": comparison, "classroom_greeting_followup": old_chat,
        "prompt_sensitivity": prompt_sensitivity(model, tokenizer, validation, device),
    }
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for row in report["perplexity"]:
        print(f'{row["model"]}: token PPL {row["perplexity"]:.2f}, {row["bits_per_byte"]:.3f} bits/byte')
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--baseline-checkpoint", type=Path)
    args = parser.parse_args()
    run_evaluation(args.output_dir, args.device, args.baseline_checkpoint)
