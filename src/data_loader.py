from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk


DATASET_NAME = "stanfordnlp/imdb"


def load_imdb_dataset(raw_path: str | Path | None = None,
                      save_raw_to: str | Path | None = None) -> DatasetDict:
    """Load IMDb from a local Hugging Face DatasetDict cache or from the Hub."""
    if raw_path is not None and Path(raw_path).exists():
        raw = load_from_disk(str(raw_path))
        print(f"Loaded raw dataset from disk: {raw_path}")
    else:
        raw = load_dataset(DATASET_NAME)
        print(f"Loaded raw dataset from Hugging Face: {DATASET_NAME}")
        if save_raw_to is not None:
            destination = Path(save_raw_to)
            destination.parent.mkdir(parents=True, exist_ok=True)
            raw.save_to_disk(str(destination))
            print(f"Saved raw dataset to: {destination}")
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
