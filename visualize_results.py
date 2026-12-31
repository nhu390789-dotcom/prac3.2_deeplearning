import json
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns
from datasets import load_from_disk
from sklearn.metrics import confusion_matrix
from transformers.utils import logging as transformers_logging

from src.data_loader import select_balanced_subset
from src.preprocessing import prepare_tokenizer
from src.training import make_test_trainer


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs/training"
MODEL_DIR = ROOT / "checkpoints/finetuned_model"


def plot_validation_tradeoff(results, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(
        title="So sánh bảy cấu hình trên validation",
        xlabel="Thời gian huấn luyện (giây)",
        ylabel="Validation accuracy",
        ylim=(75, 95),
    )
    ax.set_yticks(range(75, 96, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.margins(x=0.12)
    offsets = {"A": (8, 3), "B": (-16, 7), "C1": (-21, -10), "C2": (8, 6), "C3": (8, -8)}
    for row in results.itertuples(index=False):
        chosen = row.configuration == "C2"
        color = "#087f73" if chosen else "#66758b"
        point = (row.train_seconds, row.validation_accuracy_pct)
        ax.scatter(*point, color=color, s=90 if chosen else 22,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.annotate(
            row.configuration,
            point,
            xytext=offsets.get(row.configuration, (8, 1)),
            textcoords="offset points",
            color=color,
            weight="bold" if chosen else "normal",
        )
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_test_confusion(matrix, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.3, 4.3), layout="constrained")
    labels = ["Negative (0)", "Positive (1)"]
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
        xticklabels=labels, yticklabels=labels, linewidths=1, linecolor="white",
        annot_kws={"fontsize": 18, "fontweight": "bold"}, ax=ax,
    )
    ax.set(
        title=f"Ma trận nhầm lẫn trên {matrix.sum()} review test",
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thật",
    )
    ax.tick_params(axis="both", labelrotation=0, length=0)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    results = pd.read_csv(OUTPUT_DIR / "tuning_results.csv")
    test_result = json.loads((OUTPUT_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError("Chạy training_evaluation.ipynb để tạo model fine-tuned trước.")
    run = json.loads((MODEL_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    if run["run_id"] != test_result["selected_run_id"]:
        raise ValueError("Model đang lưu khác lượt đã chấm trong test_metrics.json.")

    transformers_logging.disable_progress_bar()
    test = load_from_disk(str(ROOT / "data/processed/test"))
    subset = select_balanced_subset(test, test_result["test_samples"], test_result["subset_seed"])
    tokenizer = prepare_tokenizer(str(MODEL_DIR))
    batch_size = run.get("configuration", {}).get("eval_batch_size", 8)
    trainer = make_test_trainer(MODEL_DIR, tokenizer, batch_size)
    predictions = trainer.predict(subset, metric_key_prefix="test")
    predicted_labels = predictions.predictions.argmax(axis=-1)
    matrix = confusion_matrix(predictions.label_ids, predicted_labels, labels=[0, 1])
    if not isclose(matrix.trace() / matrix.sum(), test_result["metrics"]["test_accuracy"]):
        raise ValueError("Accuracy từ dự đoán hiện tại khác kết quả test đã lưu.")

    plot_validation_tradeoff(results, OUTPUT_DIR / "validation_accuracy_vs_time.png")
    plot_test_confusion(matrix, OUTPUT_DIR / "test_confusion_matrix.png")
    print("Ma trận nhầm lẫn (hàng là nhãn thật, cột là nhãn dự đoán):")
    print(matrix)
    print(f"Đã lưu hai biểu đồ trong {OUTPUT_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
