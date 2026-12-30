import json
import shutil
from pathlib import Path

from datasets import load_from_disk


def _save_split_atomically(dataset, destination: Path, max_length: int) -> None:
    staging = destination.with_name(destination.name + ".staging")
    backup = destination.with_name(destination.name + ".previous")
    if backup.exists() and not destination.exists():
        backup.rename(destination)
    if staging.exists():
        shutil.rmtree(staging)

    try:
        dataset.save_to_disk(str(staging))
        restored = load_from_disk(str(staging))
        if not {"text", "label", "input_ids", "attention_mask"}.issubset(restored.column_names):
            raise ValueError(f"Saved dataset schema verification failed: {destination.name}")
        if len(restored) != len(dataset) or restored["label"] != dataset["label"]:
            raise ValueError(f"Saved dataset data verification failed: {destination.name}")
        for batch in restored.iter(batch_size=512):
            if any(len(ids) != len(mask) or len(ids) > max_length
                   for ids, mask in zip(batch["input_ids"], batch["attention_mask"])):
                raise ValueError(f"Invalid saved token sequence in {destination.name}")

        if backup.exists():
            shutil.rmtree(backup)
        if destination.exists():
            destination.rename(backup)
        try:
            staging.rename(destination)
        except OSError:
            if backup.exists() and not destination.exists():
                backup.rename(destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def save_tokenized_splits(encoded, processed_dir: Path, max_length: int) -> None:
    """Save and verify each split before replacing the previous copy."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, dataset in encoded.items():
        destination = processed_dir / name
        _save_split_atomically(dataset, destination, max_length)
        print(f"Saved and reloaded {name}: {len(dataset):,} rows -> {destination}")


def save_preparation_reports(root: Path, *, config, split_summary, quality, token_report,
                             eda_summary, log_lines) -> None:
    eda_dir = root / "outputs/eda"
    log_dir = root / "outputs/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    deduplication = quality["deduplication"]
    reports = {
        eda_dir / "quality_report.json": quality,
        eda_dir / "deduplication_report.json": deduplication,
        eda_dir / "cleaning_counts.json": {
            "source_quality": quality["splits"],
            "deduplication": deduplication,
        },
        eda_dir / "token_length_report.json": token_report,
        eda_dir / "eda_summary.json": eda_summary,
        root / "data/processed/preparation_config.json": config,
    }
    for path, report in reports.items():
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    split_summary.to_csv(eda_dir / "split_summary.csv", index=False)
    (log_dir / "preparation_validation.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
