from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer, DataCollatorWithPadding

from .model_setup import MODEL_NAME

MAX_LENGTH = 384


def prepare_tokenizer(model_name: str = MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def analyze_token_lengths(dataset, tokenizer, output_dir: str | Path,
                          max_lengths: tuple[int, ...] = (256, 384)):
    """Measure uncapped token lengths and compare truncation loss for each cap."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def count_tokens(batch):
        tokenized = tokenizer(batch["text"], truncation=False, padding=False)
        return {"token_length": [len(ids) for ids in tokenized["input_ids"]]}

    model_limit = tokenizer.model_max_length
    try:
        # This pass measures uncapped lengths only; no model forward is run.
        # Avoid the tokenizer's >512 advisory while collecting those statistics.
        tokenizer.model_max_length = int(1e9)
        lengths_ds = dataset.map(
            count_tokens, batched=True, batch_size=500,
            remove_columns=dataset.column_names,
            keep_in_memory=True,
            desc="Measuring uncapped training token lengths",
        )
    finally:
        tokenizer.model_max_length = model_limit
    lengths = lengths_ds["token_length"]
    series = pd.Series(lengths, name="token_length")
    summary = series.describe().to_dict()
    comparisons = []
    total_tokens = int(series.sum())
    for max_length in max_lengths:
        truncated_tokens = int((series - max_length).clip(lower=0).sum())
        over = int((series > max_length).sum())
        comparisons.append({
            "max_length": max_length,
            "reviews_over_limit": over,
            "percent_reviews_over_limit": 100 * over / max(1, len(series)),
            "tokens_removed_by_truncation": truncated_tokens,
            "percent_tokens_removed_from_uncapped_total": 100 * truncated_tokens / max(1, total_tokens),
            "mean_tokens_removed_per_review": truncated_tokens / max(1, len(series)),
        })
    report = {
        "training_rows": len(dataset),
        "comparison": comparisons,
        "length_statistics_including_special_tokens": summary,
    }
    pd.DataFrame(comparisons).to_csv(output_dir / "token_length_comparison.csv", index=False)
    pd.DataFrame({"token_length": lengths}).describe().to_csv(output_dir / "token_length_descriptive_statistics.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(lengths, bins=50, color="#5b8db8", edgecolor="white")
    for cap, color in zip(max_lengths, ("#c74634", "#7251a3")):
        ax.axvline(cap, color=color, linestyle="--", label=f"MAX_LENGTH = {cap}")
    ax.set(title="Uncapped DistilBERT token lengths (training rows)", xlabel="Tokens including special tokens", ylabel="Review count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "token_length_histogram.png", dpi=160)
    plt.close(fig)
    print("Token length comparison:")
    print(pd.DataFrame(comparisons).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return report


def tokenize_splits(dataset, tokenizer, max_length: int = MAX_LENGTH):
    """Tokenize without padding; use DataCollatorWithPadding later at batch time."""
    def tokenize_function(examples):
        output = tokenizer(examples["text"], truncation=True, max_length=max_length, padding=False)
        output.pop("token_type_ids", None)
        return output

    encoded = dataset.map(
        tokenize_function, batched=True, batch_size=500,
        keep_in_memory=True, desc="Tokenizing IMDb",
    )
    for name, ds in encoded.items():
        if not {"input_ids", "attention_mask", "label"}.issubset(ds.column_names):
            raise ValueError(f"Missing model inputs in {name}: {ds.column_names}")
        if len(ds) != len(dataset[name]):
            raise ValueError(f"Row count changed during tokenization in {name}")
        if ds["label"] != dataset[name]["label"]:
            raise ValueError(f"Labels changed during tokenization in {name}")
        for batch in ds.iter(batch_size=512):
            if any(len(ids) != len(mask) or len(ids) > max_length
                   for ids, mask in zip(batch["input_ids"], batch["attention_mask"])):
                raise ValueError(f"Invalid token sequence in {name}")
        sample = ds[0]
        print(f"{name} tokenized: {len(ds):,} rows; first sequence length={len(sample['input_ids'])}; label={sample['label']}")
    return encoded


def make_data_collator(tokenizer):
    """Create dynamic per-batch padding for a downstream Trainer/DataLoader."""
    return DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors="pt")


def verify_dynamic_padding(train, tokenizer):
    """Verify that a batch pads to its longest sequence."""
    lengths = [len(ids) for ids in train["input_ids"]]
    shortest = min(range(len(lengths)), key=lengths.__getitem__)
    longest = max(range(len(lengths)), key=lengths.__getitem__)
    if lengths[shortest] == lengths[longest]:
        raise ValueError("Dynamic padding check requires different sequence lengths")
    features = [
        {key: train[i][key] for key in ("input_ids", "attention_mask", "label")}
        for i in (shortest, longest)
    ]
    batch = make_data_collator(tokenizer)(features)
    if batch["input_ids"].shape[1] != lengths[longest]:
        raise ValueError("Dynamic padding check failed")
    print(f"Dynamic padding verified: lengths={lengths[shortest]}/{lengths[longest]}, "
          f"batch shape={tuple(batch['input_ids'].shape)}")
