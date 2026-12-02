"""Train three small causal LMs on pinned TinyStories train and validation samples."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import torch
from safetensors.torch import load_model, save_model
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F

from model import ATTENTION_VARIANTS, GPT, GPTConfig

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = PROJECT_DIR / "artifacts"
DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DATASET_URL = (
    f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{DATASET_REVISION}"
)
EOS_TOKEN = "<|endoftext|>"


@dataclass(frozen=True)
class TrainingConfig:
    vocab_size: int = 2048
    width: int = 192
    layers: int = 4
    query_heads: int = 8
    context_length: int = 256
    train_length: int = 128
    batch_size: int = 16
    steps: int = 1400
    learning_rate: float = 0.002
    warmup_steps: int = 80
    seed: int = 17
    train_bytes: int = 12 * 1024**2
    validation_bytes: int = 1024**2
    log_every: int = 200


def select_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def load_stories(split, limit, data_dir):
    """Read only a bounded prefix from the official split and discard its partial tail."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"tinystories-v2-gpt4-{DATASET_REVISION[:8]}-{split}-{limit}.txt"
    if not path.exists():
        request = Request(
            f"{DATASET_URL}/TinyStoriesV2-GPT4-{split}.txt",
            headers={"Range": f"bytes=0-{limit - 1}"},
        )
        with urlopen(request, timeout=60) as response:
            prefix = response.read(limit)
        complete, separator, _ = prefix.rpartition(EOS_TOKEN.encode())
        if not separator:
            raise ValueError(f"No complete TinyStories records in the {split} download.")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(complete)
        temporary.replace(path)
    content = path.read_bytes()
    stories = list(dict.fromkeys(
        story.strip() for story in content.decode("utf-8").split(EOS_TOKEN) if story.strip()
    ))
    return stories, hashlib.sha256(content).hexdigest()


def make_tokenizer(stories, vocab_size):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        stories,
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[EOS_TOKEN],
            show_progress=False,
        ),
        length=len(stories),
    )
    return tokenizer


def tokenize_stories(tokenizer, stories):
    endings = tokenizer.token_to_id(EOS_TOKEN)
    ids = []
    for result in tokenizer.encode_batch(stories):
        ids.extend(result.ids)
        ids.append(endings)
    return torch.tensor(ids, dtype=torch.long)


def sample_batch(tokens, config, generator, device):
    offsets = torch.randint(
        len(tokens) - config.train_length,
        (config.batch_size, 1),
        generator=generator,
    )
    windows = tokens[offsets + torch.arange(config.train_length + 1)].to(device)
    return windows[:, :-1], windows[:, 1:]


def next_token_loss(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))


@torch.inference_mode()
def validation_loss(model, tokens, config, device, batches=12):
    model.eval()
    sequence = torch.Generator().manual_seed(config.seed + 1)
    losses = [
        next_token_loss(model, *sample_batch(tokens, config, sequence, device))
        for _ in range(batches)
    ]
    model.train()
    return torch.stack(losses).mean().item()


def learning_rate(step, config):
    warmup = min(config.warmup_steps, config.steps // 5)
    if step < warmup:
        return config.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, config.steps - warmup - 1)
    return config.learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def train_variant(variant, model_config, config, train_tokens, val_tokens, device):
    torch.manual_seed(config.seed)
    model = GPT(model_config).to(device)
    decay, other = [], []
    for name, parameter in model.named_parameters():
        group = decay if parameter.ndim == 2 and "embed" not in name else other
        group.append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0}],
        lr=config.learning_rate,
    )
    sequence = torch.Generator().manual_seed(config.seed)
    initial_loss = validation_loss(model, val_tokens, config, device)
    history = [{"step": 0, "validation_loss": initial_loss}]
    print(f"{variant.upper()} initial validation loss {initial_loss:.3f}", flush=True)

    synchronize(device)
    start = perf_counter()
    training_seconds = 0.0
    for step in range(config.steps):
        rate = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        inputs, targets = sample_batch(train_tokens, config, sequence, device)
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, inputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (step + 1) % config.log_every == 0 or step + 1 == config.steps:
            synchronize(device)
            training_seconds += perf_counter() - start
            val_loss = validation_loss(model, val_tokens, config, device)
            row = {"step": step + 1, "train_loss": loss.item(), "validation_loss": val_loss}
            history.append(row)
            print(
                f"{variant.upper()} {step + 1}/{config.steps}  "
                f"train {row['train_loss']:.3f}  val {val_loss:.3f}  "
                f"{training_seconds:.1f}s training",
                flush=True,
            )
            start = perf_counter()
    return model, history, training_seconds


def metadata_path(directory, variant):
    return directory / f"{variant}.json"


def load_artifacts(directory, variant, device):
    directory = Path(directory)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    metadata = json.loads(metadata_path(directory, variant).read_text())
    if metadata["tokenizer_sha256"] != hashlib.sha256(tokenizer.to_str().encode()).hexdigest():
        raise ValueError(f"The {variant} checkpoint does not match the tokenizer.")
    model = GPT(GPTConfig(**metadata["model"]))
    load_model(model, directory / f"{variant}.safetensors")
    return model.to(device).eval(), tokenizer


def fit_all(config=TrainingConfig(), directory=DEFAULT_ARTIFACT_DIR, device=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = select_device(device)
    if not 0 < config.train_length <= config.context_length:
        raise ValueError("The training length must be inside the model context.")

    tokenizer_path = directory / "tokenizer.json"
    settings = asdict(config)
    completed = {}
    for variant in ATTENTION_VARIANTS:
        record = metadata_path(directory, variant)
        if record.exists() and (directory / f"{variant}.safetensors").is_file():
            metadata = json.loads(record.read_text())
            if metadata.get("training") == settings:
                completed[variant] = metadata
    if tokenizer_path.is_file() and len(completed) == len(ATTENTION_VARIANTS):
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
        if all(record["tokenizer_sha256"] == fingerprint for record in completed.values()):
            return completed

    train_stories, train_sha = load_stories("train", config.train_bytes, directory / "data")
    val_stories, val_sha = load_stories("valid", config.validation_bytes, directory / "data")
    train_set = set(train_stories)
    val_stories = [story for story in val_stories if story not in train_set]
    tokenizer = make_tokenizer(train_stories, config.vocab_size)
    tokenizer_fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
    temporary_tokenizer = tokenizer_path.with_suffix(".json.tmp")
    tokenizer.save(str(temporary_tokenizer))
    temporary_tokenizer.replace(tokenizer_path)
    train_tokens = tokenize_stories(tokenizer, train_stories)
    val_tokens = tokenize_stories(tokenizer, val_stories)
    print(
        f"TinyStories · {len(train_stories):,} train stories / {len(val_stories):,} validation stories "
        f"· {len(train_tokens):,} train tokens · {device}",
        flush=True,
    )

    for variant, kv_heads in ATTENTION_VARIANTS.items():
        if completed.get(variant, {}).get("tokenizer_sha256") == tokenizer_fingerprint:
            continue
        model_config = GPTConfig(
            vocab_size=tokenizer.get_vocab_size(),
            context_length=config.context_length,
            width=config.width,
            layers=config.layers,
            query_heads=config.query_heads,
            kv_heads=kv_heads,
        )
        model, history, training_seconds = train_variant(
            variant, model_config, config, train_tokens, val_tokens, device
        )
        metadata = {
            "model": asdict(model_config),
            "training": settings,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "device": str(device),
            "training_seconds": training_seconds,
            "training_tokens_processed": config.steps * config.batch_size * config.train_length,
            "history": history,
            "validation_perplexity": math.exp(history[-1]["validation_loss"]),
            "dataset": {
                "revision": DATASET_REVISION,
                "train_sha256": train_sha,
                "validation_sha256": val_sha,
                "train_stories": len(train_stories),
                "validation_stories": len(val_stories),
                "train_tokens": len(train_tokens),
                "validation_tokens": len(val_tokens),
            },
            "tokenizer_sha256": tokenizer_fingerprint,
        }
        temporary = directory / f"{variant}.safetensors.tmp"
        save_model(model.cpu(), temporary)
        temporary.replace(directory / f"{variant}.safetensors")
        record = metadata_path(directory, variant)
        temporary_record = record.with_suffix(".json.tmp")
        temporary_record.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary_record.replace(record)
        completed[variant] = metadata
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=TrainingConfig.steps)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    fit_all(TrainingConfig(steps=args.steps), args.artifacts, args.device)
