"""IMDb data preparation only; no model training or prediction is performed."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import DatasetDict, load_from_disk

from src.data_exploration import explore
from src.data_loader import load_imdb_dataset, split_labeled_dataset
from src.data_quality import assess_quality, deduplicate_train, verify_disjoint_review_text
from src.preprocessing import (
    MODEL_NAME, analyze_token_lengths, make_data_collator,
    prepare_tokenizer, tokenize_splits,
)


ROOT = Path(__file__).resolve().parent
SEED = 42
SUPPORTED_LENGTHS = (256, 384)


def _save_split_atomically(dataset, destination: Path) -> None:
    staging = destination.with_name(destination.name + ".staging")
    backup = destination.with_name(destination.name + ".previous")
    if staging.exists():
        shutil.rmtree(staging)
    if backup.exists():
        shutil.rmtree(backup)
    dataset.save_to_disk(str(staging))
    restored = load_from_disk(str(staging))
    if len(restored) != len(dataset) or restored["label"] != dataset["label"]:
        shutil.rmtree(staging)
        raise ValueError(f"Staging verification failed: {destination.name}")
    if destination.exists():
        destination.rename(backup)
    try:
        staging.rename(destination)
    except Exception:
        if backup.exists() and not destination.exists():
            backup.rename(destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def run_pipeline(max_length: int = 384) -> dict:
    if max_length not in SUPPORTED_LENGTHS:
        raise ValueError(f"MAX_LENGTH must be one of {SUPPORTED_LENGTHS}")
    print(f"Python={sys.version.split()[0]}; torch={torch.__version__}; CUDA={torch.cuda.is_available()}")
    raw_path = ROOT / "data" / "raw" / "imdb"
    workspace_raw = ROOT.parent.parent / "data" / "raw" / "imdb"
    if not raw_path.exists() and workspace_raw.exists():
        raw_path = workspace_raw
    raw = load_imdb_dataset(raw_path=raw_path, save_raw_to=ROOT / "data/raw/imdb")
    print(raw)

    labeled_source = DatasetDict(train=raw["train"], test=raw["test"])
    quality = assess_quality(labeled_source)
    clean_train, dedup_report = deduplicate_train(raw["train"], raw["test"])
    splits = split_labeled_dataset(clean_train, raw["test"], seed=SEED)
    cross_split_overlap = verify_disjoint_review_text(splits)
    if raw["test"] is not splits["test"]:
        raise ValueError("Test dataset was unexpectedly changed")

    split_rows = []
    for name, ds in splits.items():
        counts = {int(label): ds["label"].count(label) for label in (0, 1)}
        split_rows.append({"split": name, "rows": len(ds), "negative_0": counts[0], "positive_1": counts[1]})
    split_summary = pd.DataFrame(split_rows)
    print("Final split summary:")
    print(split_summary.to_string(index=False))
    print("Normalized cross-split overlaps:", cross_split_overlap)

    tokenizer_path = ROOT / "checkpoints" / "tokenizer"
    tokenizer = prepare_tokenizer(str(tokenizer_path) if tokenizer_path.exists() else MODEL_NAME)
    token_report = analyze_token_lengths(clean_train, tokenizer, ROOT / "outputs/eda", SUPPORTED_LENGTHS)
    encoded = tokenize_splits(splits, tokenizer, max_length)

    # EDA uses only the final supervised training rows; test stays outside analysis.
    eda_summary = explore(splits, ROOT / "outputs/eda")
    collator = make_data_collator(tokenizer)
    sequence_lengths = [len(ids) for ids in encoded["train"]["input_ids"]]
    short_index, long_index = min(enumerate(sequence_lengths), key=lambda item: item[1])[0], \
        max(enumerate(sequence_lengths), key=lambda item: item[1])[0]
    if sequence_lengths[short_index] == sequence_lengths[long_index]:
        raise ValueError("Dynamic padding smoke check could not find different sequence lengths")
    features = [
        {key: encoded["train"][i][key] for key in ("input_ids", "attention_mask", "label")}
        for i in (short_index, long_index)
    ]
    batch = collator(features)
    expected_batch_length = max(sequence_lengths[short_index], sequence_lengths[long_index])
    if batch["input_ids"].shape[1] != expected_batch_length:
        raise ValueError("Dynamic padding smoke check failed")
    print(f"Dynamic padding verified: lengths={sequence_lengths[short_index]}/{sequence_lengths[long_index]}, batch shape={tuple(batch['input_ids'].shape)}")

    processed_dir = ROOT / "data" / "processed"
    for name, split in encoded.items():
        destination = processed_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save_split_atomically(split, destination)
        restored = load_from_disk(str(destination))
        if not {"text", "label", "input_ids", "attention_mask"}.issubset(restored.column_names):
            raise ValueError(f"Saved dataset schema verification failed: {name}")
        if len(restored) != len(split) or restored["label"] != split["label"]:
            raise ValueError(f"Saved dataset data verification failed: {name}")
        for batch in restored.iter(batch_size=512):
            if any(len(ids) != len(mask) or len(ids) > max_length
                   for ids, mask in zip(batch["input_ids"], batch["attention_mask"])):
                raise ValueError(f"Invalid saved token sequence in {name}")
        print(f"Saved and reloaded {name}: {len(restored):,} rows -> {destination}")
    tokenizer.save_pretrained(tokenizer_path)

    quality["deduplication"] = dedup_report
    quality["final_splits"] = {
        row["split"]: {key: value for key, value in row.items() if key != "split"}
        for row in split_rows
    }
    quality["normalized_cross_split_overlap_after_processing"] = cross_split_overlap
    quality["processing_policy"] = {
        "duplicate_key": "strip leading/trailing whitespace and collapse consecutive whitespace; source text unchanged",
        "conflicting_duplicate_groups": "all matching train rows excluded from supervised train pool",
        "same_label_duplicate_groups": "keep one train row per normalized review",
        "test_policy": "original test split preserved without filtering",
        "seed": SEED,
        "max_length_used_for_saved_dataset": max_length,
    }
    output_dir = ROOT / "outputs" / "eda"
    (output_dir / "quality_report.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "deduplication_report.json").write_text(json.dumps(dedup_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "cleaning_counts.json").write_text(
        json.dumps({"source_quality": quality["splits"], "deduplication": dedup_report},
                   indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "token_length_report.json").write_text(json.dumps(token_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    split_summary.to_csv(output_dir / "split_summary.csv", index=False)
    config = {
        "dataset": "stanfordnlp/imdb", "model": MODEL_NAME,
        "seed": SEED, "max_length": max_length,
        "tokenization_padding": False, "training_collator": "DataCollatorWithPadding",
        "split_sizes": {name: len(ds) for name, ds in splits.items()},
    }
    (ROOT / "data/processed/preparation_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log = [
        "Preparation pipeline: SUCCESS", f"Python: {sys.version.split()[0]}",
        f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}",
        f"Dataset: stanfordnlp/imdb; unsupervised excluded; test rows preserved={len(splits['test'])}",
        f"Deduplication: {dedup_report}", f"Split sizes: {config['split_sizes']}",
        f"Normalized cross-split overlaps: {cross_split_overlap}",
        f"Token length comparison: {token_report['comparison']}",
        f"MAX_LENGTH used for saved datasets: {max_length}; dynamic collator smoke check passed",
        "All tokenized splits saved and reloaded; no training or prediction performed.",
    ]
    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "preparation_validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return {"raw": raw, "quality": quality, "deduplication": dedup_report,
            "splits": splits, "token_report": token_report, "config": config}


def main():
    parser = argparse.ArgumentParser(description="Prepare IMDb data; does not train a model.")
    parser.add_argument("--max-length", type=int, choices=SUPPORTED_LENGTHS, default=384,
                        help="Token truncation length used for saved datasets (default: 384).")
    args = parser.parse_args()
    run_pipeline(max_length=args.max_length)


if __name__ == "__main__":
    main()
