from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def explore(dataset, output_dir: str | Path) -> dict:
    """Create EDA statistics/figures; length analysis uses training rows only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, count_rows = {}, []
    for name, ds in dataset.items():
        labels = pd.Series(ds["label"]).value_counts().sort_index().to_dict()
        summary[name] = {
            "rows": len(ds), "columns": ds.column_names,
            "features": {key: str(value) for key, value in ds.features.items()},
            "labels": labels,
        }
        count_rows.extend({"split": name, "label": label, "count": count,
                           "percent": 100 * count / len(ds)} for label, count in labels.items())
    counts = pd.DataFrame(count_rows)
    counts.to_csv(output_dir / "label_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=counts, x="split", y="count", hue="label", ax=ax, palette=["#b64e4e", "#4b8c68"])
    ax.set(title="IMDb label distribution by split", xlabel="Split", ylabel="Review count")
    ax.legend(title="Label", labels=["Negative (0)", "Positive (1)"])
    plt.tight_layout()
    plt.savefig(output_dir / "label_distribution.png", dpi=160)
    plt.close()

    train = dataset["train"]
    frame = pd.DataFrame({"label": train["label"], "review_length": [len(text) for text in train["text"]],
                          "word_count": [len(text.split()) for text in train["text"]]})
    stats = frame["review_length"].describe().to_frame().join(frame["word_count"].describe(), how="outer", rsuffix="_words")
    stats.to_csv(output_dir / "review_length_descriptive_statistics.csv")
    by_label = frame.groupby("label")["review_length"].describe()
    by_label.to_csv(output_dir / "review_length_by_label.csv")
    iqr = frame["review_length"].quantile(.75) - frame["review_length"].quantile(.25)
    skew = frame["review_length"].skew()
    outlier_upper = frame["review_length"].quantile(.75) + 1.5 * iqr
    outliers = int((frame["review_length"] > outlier_upper).sum())
    summary["training_review_length_chars"] = {
        "describe": frame["review_length"].describe().to_dict(),
        "mean_word_count": float(frame["word_count"].mean()),
        "skewness": float(skew), "iqr_upper_bound": float(outlier_upper),
        "above_iqr_upper_bound": outliers,
        "note": "IQR flags are descriptive only; no reviews were removed based on length.",
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=frame, x="review_length", hue="label", bins=50, element="step", stat="count", common_norm=False, ax=ax)
    ax.set(title="IMDb review length distribution (training rows)", xlabel="Characters per review", ylabel="Review count")
    ax.legend(title="Label", labels=["Positive (1)", "Negative (0)"])
    plt.tight_layout()
    plt.savefig(output_dir / "review_length_histogram.png", dpi=160)
    plt.close()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=frame, x="label", y="review_length", ax=ax, color="#74a9cf", showfliers=True)
    ax.set(title="Review length by sentiment (training rows)", xlabel="Label (0 = Negative, 1 = Positive)", ylabel="Characters")
    plt.tight_layout()
    plt.savefig(output_dir / "review_length_boxplot.png", dpi=160)
    plt.close()
    (output_dir / "eda_summary.txt").write_text(
        f"Training review character-length skewness: {skew:.4f}\n"
        f"IQR upper fence: {outlier_upper:.0f} characters; rows above fence: {outliers:,}.\n"
        "These long reviews are retained: an IQR flag is not evidence of invalid data.\n",
        encoding="utf-8",
    )
    print("Training length statistics:\n", frame["review_length"].describe())
    print("Length by label:\n", by_label)
    print(f"Length skewness={skew:.4f}; IQR upper fence={outlier_upper:.0f}; flagged={outliers:,} (retained)")
    return summary


def report_source_text_overlap(dataset) -> dict:
    """Report source-level repeated text while documenting split row membership."""
    names = list(dataset.keys())
    seen = {}
    overlaps = {}
    for index, name in enumerate(names):
        current = set(dataset[name]["text"])
        for prior in names[:index]:
            overlaps[f"{prior}/{name}"] = len(current.intersection(seen[prior]))
        seen[name] = current
    print(f"Exact repeated review text overlap by split pair: {overlaps}")
    print("Rows are partitioned by split indices; source-level text duplicates are reported, not silently removed.")
    return overlaps
