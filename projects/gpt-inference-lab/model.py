"""Decoder-only Transformer with multi-head, grouped-query, or multi-query attention."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ATTENTION_VARIANTS = {"mha": 8, "gqa": 2, "mqa": 1}


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 256
    width: int = 128
    layers: int = 4
    query_heads: int = 8
    kv_heads: int = 8

    def __post_init__(self):
        sizes = (self.vocab_size, self.context_length, self.width, self.layers,
                 self.query_heads, self.kv_heads)
        if min(sizes) < 1:
            raise ValueError("All configuration sizes must be positive.")
        if self.width % self.query_heads or self.query_heads % self.kv_heads:
            raise ValueError("Width must divide into query heads, and query heads into KV groups.")
        if self.head_width % 2:
            raise ValueError("RoPE requires an even head width.")

    @property
    def head_width(self):
        return self.width // self.query_heads


@dataclass
class KVCache:
    keys: list[Tensor]
    values: list[Tensor]
    valid: Tensor
    token_lengths: Tensor
    length: int = 0

    @property
    def capacity(self):
        return self.valid.size(1)

    @property
    def nbytes(self):
        """Allocated key and value bytes across every layer."""
        return sum(tensor.nbytes for tensor in self.keys + self.values)


def rotate(x, cos, sin):
    """Rotate pairs of coordinates in each head by their RoPE positions."""
    first, second = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_width = config.head_width
        self.kv_heads = config.kv_heads
        self.queries_per_group = config.query_heads // config.kv_heads
        self.query = nn.Linear(config.width, config.width, bias=False)
        self.key = nn.Linear(config.width, config.kv_heads * self.head_width, bias=False)
        self.value = nn.Linear(config.width, config.kv_heads * self.head_width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, allowed, cos, sin, cache=None, layer=None):
        batch, steps, width = x.shape
        q = self.query(x).reshape(batch, steps, -1, self.head_width).transpose(1, 2)
        k = self.key(x).reshape(batch, steps, self.kv_heads, self.head_width).transpose(1, 2)
        v = self.value(x).reshape(batch, steps, self.kv_heads, self.head_width).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)

        if cache is not None:
            start, end = cache.length, cache.length + steps
            cache.keys[layer][:, :, start:end] = k
            cache.values[layer][:, :, start:end] = v
            k, v = cache.keys[layer][:, :, :end], cache.values[layer][:, :, :end]

        # Fold the query heads in each group into the row dimension of the matmul.
        # Every group reads its one K/V head without making copies across query heads.
        q = q.reshape(batch, self.kv_heads, self.queries_per_group * steps, self.head_width)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.reshape(batch, self.kv_heads, self.queries_per_group, steps, k.size(2))
        # A finite sentinel also keeps the discarded outputs of left-padded queries finite.
        scores = scores.masked_fill(~allowed[:, None, None], torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).flatten(2, 3)
        context = (weights @ v).reshape(batch, -1, steps, self.head_width)
        return self.output(context.transpose(1, 2).reshape(batch, steps, width))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.width, eps=1e-5)
        self.attention = CausalAttention(config)
        self.ffn_norm = nn.RMSNorm(config.width, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(config.width, 4 * config.width, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.width, config.width, bias=False),
        )

    def forward(self, x, allowed, cos, sin, cache, layer):
        x = x + self.attention(self.attention_norm(x), allowed, cos, sin, cache, layer)
        return x + self.ffn(self.ffn_norm(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.layers))
        self.final_norm = nn.RMSNorm(config.width, eps=1e-5)

        positions = torch.arange(config.context_length)
        frequencies = 10_000 ** (
            -torch.arange(0, config.head_width, 2, dtype=torch.float32) / config.head_width
        )
        angles = positions[:, None] * frequencies[None, :]
        self.register_buffer("positions", positions, persistent=False)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)
        # Two residual branches per block add updates to the same stream.
        residual_std = 0.02 / math.sqrt(2 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.output.weight, std=residual_std)
            nn.init.normal_(block.ffn[-1].weight, std=residual_std)

    def cache_bytes(self, batch_size: int, cache_length: int) -> int:
        c = self.config
        bytes_per_element = self.token_embedding.weight.element_size()
        return 2 * c.layers * batch_size * c.kv_heads * cache_length * c.head_width * bytes_per_element

    def create_cache(self, batch_size: int, capacity: int | None = None) -> KVCache:
        c = self.config
        capacity = c.context_length if capacity is None else capacity
        if batch_size < 1 or not 1 <= capacity <= c.context_length:
            raise ValueError("Cache needs a positive batch size and a capacity within the context length.")
        weight = self.token_embedding.weight
        shape = (batch_size, c.kv_heads, capacity, c.head_width)
        return KVCache(
            keys=[weight.new_empty(shape) for _ in self.blocks],
            values=[weight.new_empty(shape) for _ in self.blocks],
            valid=torch.zeros(batch_size, capacity, device=weight.device, dtype=torch.bool),
            token_lengths=torch.zeros(batch_size, device=weight.device, dtype=torch.long),
        )

    def forward(
        self,
        input_ids: Tensor,
        *,
        cache: KVCache | None = None,
        attention_mask: Tensor | None = None,
        last_only: bool = False,
    ) -> Tensor:
        """Return next-token logits. The optional mask marks valid input IDs in this call."""
        batch, steps = input_ids.shape
        start = 0 if cache is None else cache.length
        end = start + steps
        if steps < 1 or end > self.config.context_length:
            raise ValueError("Input length must fit the model context.")
        if attention_mask is not None and (
            attention_mask.shape != input_ids.shape or attention_mask.dtype != torch.bool
        ):
            raise ValueError("Attention mask must have the input shape and boolean dtype.")

        allowed = (self.positions[None, :end] <= self.positions[start:end, None])[None]
        position_ids = self.positions[None, start:end]
        if cache is not None:
            if batch != cache.valid.size(0) or end > cache.capacity:
                raise ValueError("Input must fit the allocated cache batch and capacity.")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            cache.valid[:, start:end] = attention_mask
            allowed = allowed & cache.valid[:, None, :end]
            # RoPE positions count real tokens, which can differ by row in a left-padded batch.
            lengths = cache.token_lengths[:, None] + attention_mask.long().cumsum(dim=-1)
            position_ids = (lengths - 1).clamp_min(0)
        elif attention_mask is not None:
            allowed = allowed & attention_mask[:, None, :]
            position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

        cos = self.rope_cos[position_ids][:, None]
        sin = self.rope_sin[position_ids][:, None]
        x = self.token_embedding(input_ids)
        for layer, block in enumerate(self.blocks):
            x = block(x, allowed, cos, sin, cache, layer)
        if cache is not None:
            cache.token_lengths.copy_(lengths[:, -1])
            cache.length = end
        if last_only:
            x = x[:, -1:]
        # Tie the vocabulary projection to the input embedding weights.
        return F.linear(self.final_norm(x), self.token_embedding.weight)
