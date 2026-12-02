"""Greedy single-request or batched decoding through one generation loop."""

from collections.abc import Callable

import torch

from model import GPT


@torch.inference_mode()
def generate(
    model: GPT,
    prompts: list[list[int]],
    max_new_tokens: int,
    *,
    use_cache: bool = True,
    eos_id: int | None = None,
    on_step: Callable[[list[int | None]], None] | None = None,
) -> list[list[int]]:
    """Generate continuation IDs. The callback gets one new ID per active row per step."""
    if not prompts or not all(prompts):
        raise ValueError("Provide at least one prompt, with at least one token per prompt.")
    if max_new_tokens < 0:
        raise ValueError("The new-token limit must be nonnegative.")
    batch_size = len(prompts)
    end = max(map(len, prompts))
    capacity = end + max_new_tokens
    if capacity > model.config.context_length:
        raise ValueError("The longest prompt and new-token limit must fit the model context.")

    generated = [[] for _ in prompts]
    if max_new_tokens == 0:
        return generated

    device = model.token_embedding.weight.device
    tokens = torch.zeros(batch_size, capacity, device=device, dtype=torch.long)
    valid = torch.zeros_like(tokens, dtype=torch.bool)
    # Align the last prompt token in every row so one forward pass can decode the batch.
    for row, prompt in enumerate(prompts):
        tokens[row, end - len(prompt):end] = torch.tensor(prompt, device=device)
        valid[row, end - len(prompt):end] = True

    cache = model.create_cache(batch_size, capacity) if use_cache else None
    finished = [False] * batch_size
    for step in range(max_new_tokens):
        start = cache.length if cache is not None else 0
        logits = model(
            tokens[:, start:end], cache=cache, attention_mask=valid[:, start:end], last_only=True
        )
        proposed = logits[:, -1].argmax(dim=-1).tolist()
        emitted = []
        for row, token in enumerate(proposed):
            if finished[row]:
                emitted.append(None)
                continue
            emitted.append(token)
            generated[row].append(token)
            finished[row] = token == eos_id
        if on_step is not None:
            on_step(emitted)
        if all(finished) or step + 1 == max_new_tokens:
            break

        next_ids = [token if token is not None else 0 for token in emitted]
        tokens[:, end] = torch.tensor(next_ids, device=device)
        valid[:, end] = torch.tensor([token is not None for token in emitted], device=device)
        end += 1
    return generated
