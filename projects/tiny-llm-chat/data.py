"""Load pinned public dialogue corpora and build overlap-aware training windows."""

from collections import Counter
from collections.abc import Iterator, Sequence
from hashlib import blake2b
import json
from random import Random

from huggingface_hub import hf_hub_download

Dialogue = tuple[tuple[str, str], ...]
IGNORE_LABEL = -100

# Everyday Conversations is also a component in SmolSmolTalk. Load its separate
# split directly and exclude that component from the broad shard.
DATASETS = (
    {
        "id": "HuggingFaceTB/everyday-conversations-llama3.1-2k",
        "revision": "14f543216b9ba42b6b951dc5bd199460d193b162",
        "train": "data/train_sft-00000-of-00001.parquet",
        "test": "data/test_sft-00000-of-00001.parquet",
        "license": "Apache-2.0",
    },
    {
        "id": "HuggingFaceTB/smol-smoltalk",
        "revision": "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
        "train": "data/train-00000-of-00004.parquet",
        "test": "data/test-00000-of-00001.parquet",
        "license": "Apache-2.0",
    },
)

EVALUATION_PROMPTS = (
    "yo",
    "what are you talking about",
    "Why is the sky blue?",
    "How do you boil an egg?",
    "Write two sentences about a fox that discovers a library.",
)


def _turns(messages) -> Dialogue:
    """Keep up to four short alternating turns with their original text."""
    pairs = []
    for index in range(0, min(len(messages) - 1, 8), 2):
        user, assistant = messages[index:index + 2]
        if user["role"] != "user" or assistant["role"] != "assistant":
            return ()
        prompt, reply = user["content"].strip(), assistant["content"].strip()
        if not prompt or not reply or len(prompt) > 600 or len(reply) > 800:
            break
        if not pairs and "```" in (prompt + reply):
            return ()
        pairs.append((prompt, reply))
    return tuple(pairs)


def _fingerprint(dialogue) -> bytes:
    normalized = [[" ".join(text.casefold().split()) for text in pair] for pair in dialogue]
    return blake2b(json.dumps(normalized, ensure_ascii=False).encode("utf-8"), digest_size=16).digest()


def _sample_dataset(dataset, split, limit, rng, excluded):
    from pyarrow.parquet import ParquetFile

    if not limit:
        return []
    path = hf_hub_download(
        repo_id=dataset["id"], filename=dataset[split], revision=dataset["revision"],
        repo_type="dataset",
    )
    table = ParquetFile(path)
    columns = ["messages"]
    if "source" in table.schema_arrow.names:
        columns.append("source")
    seen, selected = set(excluded), []
    eligible = 0
    for batch in table.iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            source = row.get("source", "everyday-conversations")
            if len(columns) > 1 and (
                "everyday-conversations" in source or "identity" in source
            ):
                continue
            turns = _turns(row["messages"])
            if not turns:
                continue
            fingerprint = _fingerprint(turns)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            eligible += 1
            item = (turns, dataset["id"], source)
            # Reservoir sampling sees the entire shard and avoids selecting its
            # first contiguous block of similar prompts.
            if len(selected) < limit:
                selected.append(item)
            else:
                slot = rng.randrange(eligible)
                if slot < limit:
                    selected[slot] = item
    return selected


def _load_split(split, limit, rng, excluded):
    everyday = _sample_dataset(DATASETS[0], split, (limit + 3) // 4, rng, excluded)
    excluded = excluded | {_fingerprint(dialogue) for dialogue, _, _ in everyday}
    broad = _sample_dataset(DATASETS[1], split, limit - len(everyday), rng, excluded)
    selected = everyday + broad
    rng.shuffle(selected)
    if len(selected) < limit:
        raise ValueError(f"Only {len(selected)} eligible {split} dialogues are available")
    metadata = {
        "dialogues": len(selected),
        "turns": sum(len(dialogue) for dialogue, _, _ in selected),
        "text_bytes": sum(
            len(text.encode("utf-8")) for dialogue, _, _ in selected for pair in dialogue for text in pair
        ),
        "by_dataset": dict(Counter(dataset for _, dataset, _ in selected)),
        "by_source": dict(Counter(source for _, _, source in selected)),
    }
    return tuple(dialogue for dialogue, _, _ in selected), metadata


def load_dialogues(train_limit=12000, validation_limit=160, seed=7):
    """Return deterministic training and held-out public dialogues and provenance."""
    if min(train_limit, validation_limit) < 1:
        raise ValueError("Each split needs at least one dialogue")
    rng = Random(seed)
    validation, validation_metadata = _load_split("test", validation_limit, rng, set())
    excluded = {_fingerprint(dialogue) for dialogue in validation}
    train, train_metadata = _load_split("train", train_limit, rng, excluded)
    metadata = {
        "seed": seed,
        "datasets": list(DATASETS),
        "train": train_metadata,
        "validation": validation_metadata,
    }
    return train, validation, metadata


def sliding_windows(
    ids: Sequence[int],
    labels: Sequence[int],
    context_length: int,
    stride: int,
) -> Iterator[tuple[list[int], list[int]]]:
    """Yield unshifted causal windows, with each eligible target scored once.

    The model scores label j from the prediction at input position j-1.
    Overlaps provide history to the next window, so overlapping labels already
    scored in an earlier window receive IGNORE_LABEL. Position zero always
    serves as history and takes no loss.
    """
    if len(ids) != len(labels):
        raise ValueError("ids and labels must have the same length")
    if not 1 <= stride < context_length:
        raise ValueError("stride must be positive and smaller than context_length")

    covered_until = 1
    for start in range(0, len(ids) - 1, stride):
        end = min(start + context_length, len(ids))
        score_from = max(start + 1, covered_until)
        window_labels = [IGNORE_LABEL] * (score_from - start)
        window_labels.extend(labels[score_from:end])
        if any(label != IGNORE_LABEL for label in window_labels):
            yield list(ids[start:end]), window_labels
        if end == len(ids):
            break
        covered_until = end
