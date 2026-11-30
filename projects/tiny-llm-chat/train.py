"""Train the compact conversational RNN on public dialogue datasets."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from data import load_dialogues, sliding_windows
from tiny_lm import ARTIFACT_DIR, TinyRNN, encode_dialogue, select_device, train_tokenizer


def make_windows(dialogues, tokenizer, context_length, stride):
    return [
        (ids, labels)
        for dialogue in dialogues
        for ids, labels in sliding_windows(
            *encode_dialogue(tokenizer, dialogue), context_length, stride
        )
        if any(label != -100 for label in labels[1:])
    ]


def pad_batch(windows, pad_id, device):
    length = max(len(ids) for ids, _ in windows)
    x = torch.full((len(windows), length), pad_id, dtype=torch.long)
    y = torch.full_like(x, -100)
    for row, (ids, labels) in enumerate(windows):
        x[row, :len(ids)] = torch.as_tensor(ids)
        y[row, :len(labels)] = torch.as_tensor(labels)
    return x.to(device), y.to(device)


@torch.inference_mode()
def validation_ppl(model, windows, pad_id, batch_size, device):
    model.eval()
    total_loss, tokens = 0.0, 0
    for start in range(0, len(windows), batch_size):
        x, labels = pad_batch(windows[start:start + batch_size], pad_id, device)
        logits, _ = model(x[:, :-1])
        targets = labels[:, 1:]
        total_loss += F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="sum", ignore_index=-100
        ).item()
        tokens += (targets != -100).sum().item()
    return math.exp(total_loss / tokens)


def run_training(output_dir=ARTIFACT_DIR, steps=6000, batch_size=32, context_length=96,
                 stride=48, lr=0.0015, seed=7, device=None, train_limit=12000,
                 validation_limit=160, vocab_size=3072, embedding_dim=192,
                 hidden_size=384, num_layers=2):
    output_dir = Path(output_dir)
    if steps < 1 or batch_size < 1:
        raise ValueError("Training steps and batch size must be positive")
    device = torch.device(device or select_device())
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    train_dialogues, val_dialogues, data = load_dialogues(train_limit, validation_limit, seed)
    print(f"Loaded {len(train_dialogues):,} public training dialogues and {len(val_dialogues):,} held-out dialogues.", flush=True)
    tokenizer = train_tokenizer(train_dialogues, vocab_size)
    train_windows = make_windows(train_dialogues, tokenizer, context_length, stride)
    val_windows = make_windows(val_dialogues, tokenizer, context_length, stride)
    pad = tokenizer.pad_token_id
    train_x, train_labels = pad_batch(train_windows, pad, device)
    train_window_count = len(train_windows)
    del train_windows
    model = TinyRNN(tokenizer.vocab_size, embedding_dim, hidden_size, num_layers)
    for name, parameter in model.rnn.named_parameters():
        if name.startswith("weight_hh"):
            torch.nn.init.orthogonal_(parameter)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    before = validation_ppl(model, val_windows, pad, batch_size, device)
    print(f"{device} | {train_window_count:,} training windows | initial held-out PPL {before:.2f}", flush=True)
    history = []
    recent_losses = []
    validation_interval = max(1, steps // 12)
    for step in range(1, steps + 1):
        model.train()
        picks = torch.randint(train_window_count, (batch_size,), generator=generator).to(device)
        x = train_x[picks]
        labels = train_labels[picks]
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent_losses.append(loss.item())
        if step % 100 == 0 or step % validation_interval == 0 or step == steps:
            val = None
            if step % validation_interval == 0 or step == steps:
                val = validation_ppl(model, val_windows, pad, batch_size, device)
                print(f"step {step:4d}/{steps} | train loss {sum(recent_losses)/len(recent_losses):.3f} | held-out PPL {val:.2f} | {time.perf_counter()-start:.0f}s", flush=True)
            history.append({"step": step, "train_loss": sum(recent_losses) / len(recent_losses), "val_ppl": val})
            recent_losses.clear()
    report = {
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_dialogues": len(train_dialogues),
        "validation_dialogues": len(val_dialogues),
        "train_windows": train_window_count,
        "data": data,
        "vocab_size": tokenizer.vocab_size,
        "initial_validation_ppl": before,
        "validation_ppl": history[-1]["val_ppl"],
        "seconds": time.perf_counter() - start,
        "history": history,
        "config": {
            "steps": steps, "batch_size": batch_size, "context_length": context_length,
            "stride": stride, "lr": lr, "seed": seed, "embedding_dim": model.embedding.embedding_dim,
            "hidden_size": hidden_size, "num_layers": num_layers,
            "train_limit": train_limit, "validation_limit": validation_limit, "vocab_size": vocab_size,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()},
              str(output_dir / "rnn.safetensors"))
    tokenizer.save(output_dir / "tokenizer.json")
    (output_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()
    run_training(args.output_dir, steps=args.steps, batch_size=args.batch_size, device=args.device)
