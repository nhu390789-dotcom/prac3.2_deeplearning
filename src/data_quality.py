import re
from collections import Counter, defaultdict

from datasets import Dataset, DatasetDict


def normalize_review(text: str) -> str:
    """Normalize whitespace for matching only; returnable source text is untouched."""
    return re.sub(r"\s+", " ", text.strip())


def assess_quality(dataset: DatasetDict) -> dict:
    """Audit labeled source splits, including normalized duplicate groups."""
    report = {"splits": {}}
    normalized_sets = {}
    for name, ds in dataset.items():
        texts, labels = ds["text"], ds["label"]
        groups = defaultdict(list)
        null_text = blank_text = null_label = invalid_label = 0
        for index, (text, label) in enumerate(zip(texts, labels)):
            if text is None:
                null_text += 1
            elif not text.strip():
                blank_text += 1
            else:
                groups[normalize_review(text)].append((index, label))
            if label is None:
                null_label += 1
            elif label not in (0, 1):
                invalid_label += 1

        duplicate_groups = [rows for rows in groups.values() if len(rows) > 1]
        same_label_groups = [rows for rows in duplicate_groups if len({label for _, label in rows}) == 1]
        conflict_groups = [rows for rows in duplicate_groups if len({label for _, label in rows}) > 1]
        report["splits"][name] = {
            "rows_initial": len(ds),
            "missing_text_rows": null_text,
            "empty_or_whitespace_text_rows": blank_text,
            "missing_label_rows": null_label,
            "invalid_label_rows": invalid_label,
            "normalized_duplicate_groups": len(duplicate_groups),
            "rows_in_duplicate_groups": sum(len(rows) for rows in duplicate_groups),
            "same_label_duplicate_groups": len(same_label_groups),
            "same_label_extra_rows": sum(len(rows) - 1 for rows in same_label_groups),
            "conflicting_duplicate_groups": len(conflict_groups),
            "conflicting_rows_excluded": sum(len(rows) for rows in conflict_groups),
            "label_counts_initial": dict(Counter(labels)),
        }
        normalized_sets[name] = set(groups)

    names = list(dataset.keys())
    report["normalized_cross_split_overlap_initial"] = {
        f"{left}/{right}": len(normalized_sets[left] & normalized_sets[right])
        for i, left in enumerate(names) for right in names[i + 1:]
    }
    return report


def _valid_indices(ds: Dataset) -> list[int]:
    return [i for i, row in enumerate(ds) if row["text"] is not None
            and bool(row["text"].strip()) and row["label"] in (0, 1)]


def deduplicate_train(train: Dataset, test: Dataset) -> tuple[Dataset, dict]:
    """Clean and deduplicate train before split; never mutate or filter benchmark test."""
    before = len(train)
    valid_indices = _valid_indices(train)
    valid = train.select(valid_indices)
    groups = defaultdict(list)
    for index, (text, label) in enumerate(zip(valid["text"], valid["label"])):
        groups[normalize_review(text)].append((index, label))

    test_keys = {normalize_review(text) for text in test["text"] if text is not None}
    original_train_overlap_rows = sum(
        normalize_review(text) in test_keys for text in valid["text"]
    )
    original_train_overlap_keys = len({
        normalize_review(text) for text in valid["text"]
        if normalize_review(text) in test_keys
    })
    conflict_indices, duplicate_indices, test_match_indices = set(), set(), set()
    conflict_groups = same_label_groups = 0
    same_label_extra_rows = 0
    matching_keys = set()
    for key, rows in groups.items():
        labels = {label for _, label in rows}
        if len(labels) > 1:
            conflict_groups += 1
            conflict_indices.update(index for index, _ in rows)
            continue
        if len(rows) > 1:
            same_label_groups += 1
            same_label_extra_rows += len(rows) - 1
            duplicate_indices.update(index for index, _ in rows[1:])
        if key in test_keys:
            matching_keys.add(key)
            test_match_indices.add(rows[0][0])

    excluded = conflict_indices | duplicate_indices | test_match_indices
    keep = [i for i in range(len(valid)) if i not in excluded]
    cleaned_train = valid.select(keep)
    report = {
        "train_rows_initial": before,
        "train_invalid_rows_removed": before - len(valid),
        "same_label_duplicate_groups": same_label_groups,
        "same_label_duplicate_rows_removed": len(duplicate_indices),
        "conflicting_duplicate_groups": conflict_groups,
        "conflicting_rows_removed": len(conflict_indices),
        "original_train_rows_matching_test": original_train_overlap_rows,
        "original_train_unique_review_keys_matching_test": original_train_overlap_keys,
        "unique_review_keys_overlapping_original_test": len(matching_keys),
        "train_rows_removed_due_to_test_overlap": len(test_match_indices),
        "train_rows_final_before_split": len(cleaned_train),
        "test_rows_preserved": len(test),
        "train_rows_removed_total": before - len(cleaned_train),
    }
    return cleaned_train, report


def verify_disjoint_review_text(splits: DatasetDict) -> dict:
    """Assert normalized review contents do not cross train/validation/test splits."""
    keys = {
        name: {normalize_review(text) for text in ds["text"] if text is not None}
        for name, ds in splits.items()
    }
    overlaps = {}
    names = list(splits.keys())
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            count = len(keys[left] & keys[right])
            overlaps[f"{left}/{right}"] = count
            if count:
                raise ValueError(f"Normalized review overlap remains between {left} and {right}: {count}")
    return overlaps
