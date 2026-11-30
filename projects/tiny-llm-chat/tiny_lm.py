"""Byte-level BPE, a Chapter 8 RNN, and next-token generation."""
from dataclasses import dataclass
from pathlib import Path
import json

import torch
from torch import nn
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.decoders import DecodeStream

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
GPT2_MODEL = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SPECIAL = ("<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>")
METHODS = ("greedy", "beam", "sample", "top-k", "top-p", "min-p")


class ByteTokenizer:
    def __init__(self, tokenizer):
        self.backend = tokenizer
        # Interpret reserved strings in user input as ordinary text.
        self.backend.encode_special_tokens = True
        self.control_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL}
        self.pad_token_id = self.control_ids["<pad>"]
        self.eos_token_id = self.control_ids["<eos>"]
        self.vocab_size = tokenizer.get_vocab_size()

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.backend.decode(list(ids), skip_special_tokens=True)

    def id_to_token(self, token_id):
        return self.backend.id_to_token(int(token_id))

    def save(self, path):
        self.backend.save(str(path))

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(path)))


def train_tokenizer(dialogues, vocab_size=1024):
    """Keep all 256 bytes and learn frequent merges from training text."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=list(SPECIAL),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(
        (text for dialogue in dialogues for turn in dialogue for text in turn), trainer
    )
    return ByteTokenizer(tokenizer)


def encode_dialogue(tokenizer, dialogue):
    """Mark assistant content and end-of-turn IDs as loss targets."""
    ids = [tokenizer.control_ids["<bos>"]]
    labels = [-100]
    for user, assistant in dialogue:
        prompt = [
            tokenizer.control_ids["<user>"],
            *tokenizer.encode(user),
            tokenizer.control_ids["<assistant>"],
        ]
        answer = [*tokenizer.encode(assistant), tokenizer.eos_token_id]
        ids.extend(prompt + answer)
        labels.extend([-100] * len(prompt) + answer)
    return ids, labels


def format_chat(tokenizer, messages):
    ids = [tokenizer.control_ids["<bos>"]]
    for message in messages:
        role = message["role"]
        ids.append(tokenizer.control_ids[f"<{role}>"])
        ids.extend(tokenizer.encode(message["content"]))
        if role == "assistant":
            ids.append(tokenizer.eos_token_id)
    ids.append(tokenizer.control_ids["<assistant>"])
    return ids


class TinyRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=96, hidden_size=160, num_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids, state=None):
        states, state = self.rnn(self.embedding(ids), state)
        return self.output(states), state


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device=None, checkpoint=None):
    checkpoint = ARTIFACT_DIR / "rnn.safetensors" if checkpoint is None else Path(checkpoint)
    tokenizer = ByteTokenizer.load(checkpoint.with_name("tokenizer.json"))
    training = json.loads(checkpoint.with_name("training.json").read_text())
    config = training["config"]
    model = TinyRNN(tokenizer.vocab_size, config["embedding_dim"], config["hidden_size"],
                    config.get("num_layers", 1))
    model.load_state_dict(load_file(str(checkpoint)))
    return model.to(device or select_device()).eval(), tokenizer


def sampling_probs(logits, method, temperature=0.8, top_k=20, top_p=0.9, min_p=0.05):
    """Return the sampling distribution for one next-token logit row."""
    if method == "greedy":
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(
            0, logits.argmax().reshape(1), 1.0
        )
    if method not in {"sample", "top-k", "top-p", "min-p"}:
        raise ValueError(f"{method!r} does not define a token sampler")
    if temperature <= 0 or top_k < 1 or not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError("Invalid temperature or sampling cutoff")
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if method == "top-k":
        selected = probs.topk(min(top_k, probs.numel())).indices
        probs = torch.zeros_like(probs).scatter_(0, selected, probs[selected])
    elif method == "top-p":
        sorted_probs, indices = probs.sort(descending=True, stable=True)
        # Keep the token that crosses the cumulative threshold.
        keep = (sorted_probs.cumsum(0) - sorted_probs) < top_p
        probs = torch.zeros_like(probs).scatter_(0, indices, sorted_probs * keep)
    elif method == "min-p":
        probs = probs * (probs >= min_p * probs.max())
    return probs / probs.sum()


@dataclass(frozen=True)
class GenerationConfig:
    method: str = "min-p"
    temperature: float = 0.8
    top_k: int = 20
    top_p: float = 0.9
    min_p: float = 0.05
    beam_size: int = 3
    max_new_tokens: int = 64
    context_window: int = 256
    seed: int = 7

    def __post_init__(self):
        if self.method not in METHODS or self.max_new_tokens < 1 or self.context_window < 4:
            raise ValueError("Invalid method, token limit, or context window")
        if not 1 <= self.beam_size <= 16:
            raise ValueError("Beam width must be between 1 and 16")


@dataclass(frozen=True)
class GenerationEvent:
    kind: str
    text: str = ""
    token_ids: tuple = ()
    finish_reason: str | None = None
    window_rebuilds: int = 0
    mean_logprob: float | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: tuple
    finish_reason: str
    window_rebuilds: int
    mean_logprob: float | None = None


def _next_logits(model, ids, state=None):
    device = model.embedding.weight.device
    inputs = torch.tensor(ids, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits, state = model(inputs, state)
        return logits[:, -1].float().cpu(), state


def _valid_logits(row, tokenizer):
    banned = [value for value in tokenizer.control_ids.values() if value != tokenizer.eos_token_id]
    masked = row.clone()
    masked[banned] = -torch.inf
    return masked


def _beam_search(model, tokenizer, prompt, config, stopped):
    # Each candidate keeps its own token history and original model log-probability.
    beams = [((), 0.0)]
    eos = tokenizer.eos_token_id

    def rank(beam):
        tokens, score = beam
        return score / max(1, len(tokens)) ** 0.7

    for _ in range(config.max_new_tokens):
        active = [beam for beam in beams if not beam[0] or beam[0][-1] != eos]
        if not active or stopped():
            break
        inputs = [(prompt + list(tokens))[-config.context_window:] for tokens, _ in active]
        logits, _ = _next_logits(model, inputs)
        proposals = [beam for beam in beams if beam[0] and beam[0][-1] == eos]
        for row, (tokens, score) in zip(logits, active):
            base_logprobs = row.log_softmax(0)
            ids = _valid_logits(row, tokenizer).topk(config.beam_size).indices.tolist()
            proposals.extend((tokens + (token,), score + base_logprobs[token].item()) for token in ids)
        beams = sorted(proposals, key=rank, reverse=True)[:config.beam_size]
    tokens, score = beams[0]
    ended = bool(tokens and tokens[-1] == eos)
    mean = score / len(tokens) if tokens else None
    reason = "cancelled" if stopped() else "eos" if ended else "length"
    return tokens[:-1] if ended else tokens, mean, reason


def stream_generate(model, tokenizer, messages, config=GenerationConfig(), stop_check=None):
    """Yield complete Unicode text deltas and then generation metadata."""
    stopped = stop_check or (lambda: False)
    prompt = format_chat(tokenizer, messages)
    if config.method == "beam":
        ids, mean, reason = _beam_search(model, tokenizer, prompt, config, stopped)
        text = tokenizer.decode(ids)
        # Candidate rankings can change until search ends.
        if text and not stopped():
            yield GenerationEvent("delta", text)
        yield GenerationEvent("done", text, ids, reason, mean_logprob=mean)
        return

    generator = torch.Generator().manual_seed(config.seed)
    window = config.context_window
    headroom = min(16, window // 4)
    recent = prompt[-window:]
    logits, state = _next_logits(model, [recent])
    generated, scores = [], []
    decoder = DecodeStream(skip_special_tokens=True)
    emitted = []
    rebuilds = 0
    reason = "length"
    for step in range(config.max_new_tokens):
        if stopped():
            reason = "cancelled"
            break
        base = logits[0]
        probs = sampling_probs(
            _valid_logits(base, tokenizer), config.method, config.temperature,
            config.top_k, config.top_p, config.min_p,
        )
        token = torch.multinomial(probs, num_samples=1, generator=generator).item()
        scores.append(base.log_softmax(0)[token].item())
        if token == tokenizer.eos_token_id:
            reason = "eos"
            break
        generated.append(token)
        # Emit only complete characters, even when their bytes span several tokens.
        if chunk := decoder.step(tokenizer.backend, token):
            emitted.append(chunk)
            yield GenerationEvent("delta", chunk)
        if step + 1 == config.max_new_tokens or stopped():
            if stopped():
                reason = "cancelled"
            break
        recent.append(token)
        if len(recent) > window:
            recent = recent[-(window - headroom):]
            logits, state = _next_logits(model, [recent])
            rebuilds += 1
        else:
            logits, state = _next_logits(model, [[token]], state)

    rendered = tokenizer.decode(generated)
    emitted = ''.join(emitted)
    if rendered.startswith(emitted) and len(rendered) > len(emitted) and reason != "cancelled":
        yield GenerationEvent("delta", rendered[len(emitted):])
    mean = sum(scores) / len(scores) if scores else None
    yield GenerationEvent("done", rendered, tuple(generated), reason, rebuilds, mean)


def generate(model, tokenizer, messages, config=GenerationConfig()):
    for event in stream_generate(model, tokenizer, messages, config):
        if event.kind == "done":
            return GenerationResult(
                event.text, event.token_ids, event.finish_reason,
                event.window_rebuilds, event.mean_logprob,
            )
    raise RuntimeError("Generation ended without a result")
