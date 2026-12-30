from collections import Counter
from pathlib import Path
from random import Random

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk


DATASET_NAME = "stanfordnlp/imdb"


def select_balanced_subset(dataset: Dataset, size: int, seed: int) -> Dataset:
    """Select equal numbers of the two labels with a reproducible row order."""
    if size <= 0 or size % 2:
        raise ValueError("Subset size must be positive and even")
    indices_by_label = {0: [], 1: []}
    for index, label in enumerate(dataset["label"]):
        indices_by_label[label].append(index)
    per_label = size // 2
    if any(len(indices) < per_label for indices in indices_by_label.values()):
        raise ValueError(f"Each label must have at least {per_label} rows")

    rng = Random(seed)
    selected = []
    for indices in indices_by_label.values():
        selected.extend(rng.sample(indices, per_label))
    rng.shuffle(selected)
    return dataset.select(selected)


def load_imdb_dataset(raw_path: str | Path | None = None) -> DatasetDict:
    """Load IMDb from a local Hugging Face DatasetDict cache or from the Hub."""
    if raw_path is not None and Path(raw_path).exists():
        raw = load_from_disk(str(raw_path))
        print(f"Loaded raw dataset from disk: {raw_path}")
    else:
        raw = load_dataset(DATASET_NAME)
        print(f"Loaded raw dataset from Hugging Face: {DATASET_NAME}")
    if not {"train", "test", "unsupervised"}.issubset(raw.keys()):
        raise ValueError(f"Unexpected IMDb splits: {list(raw.keys())}")
    for name in ("train", "test"):
        if raw[name].column_names != ["text", "label"]:
            raise ValueError(f"Unexpected columns in {name}: {raw[name].column_names}")
        if set(raw[name]["label"]) != {0, 1}:
            raise ValueError(f"Unexpected labels in {name}")
    return raw


def split_labeled_dataset(clean_train: Dataset, original_test: Dataset,
                          seed: int = 42, validation_fraction: float = 0.1) -> DatasetDict:
    """Stratify the deduplicated, test-disjoint train pool; keep test unchanged."""
    if len(clean_train) == 0 or len(original_test) == 0:
        raise ValueError("Train and test must both contain rows")
    if set(clean_train["label"]) != {0, 1}:
        raise ValueError("Deduplicated train data must retain both labels")
    indexed = clean_train.flatten_indices(keep_in_memory=True).add_column(
        "_source_row_id", list(range(len(clean_train)))
    )
    split = indexed.train_test_split(
        test_size=validation_fraction, seed=seed,
        stratify_by_column="label",
    )
    train_ids = set(split["train"]["_source_row_id"])
    validation_ids = set(split["test"]["_source_row_id"])
    if train_ids & validation_ids or train_ids | validation_ids != set(range(len(clean_train))):
        raise ValueError("Train/validation split reused or lost a source row")
    result = DatasetDict(
        train=split["train"].remove_columns("_source_row_id"),
        validation=split["test"].remove_columns("_source_row_id"),
        test=original_test,
    )
    if len(result["train"]) + len(result["validation"]) != len(clean_train):
        raise ValueError("Train/validation split did not preserve all deduplicated rows")
    for name, ds in result.items():
        if set(ds.column_names) != {"text", "label"}:
            raise ValueError(f"Unexpected columns in {name}: {ds.column_names}")
        if set(ds["label"]) != {0, 1}:
            raise ValueError(f"Unexpected labels in {name}: {set(ds['label'])}")
        print(f"{name}: {len(ds):,} rows; labels={dict(Counter(ds['label']))}")
    if result["test"] is not original_test:
        raise RuntimeError("Test split must remain the original Dataset object")
    return result
