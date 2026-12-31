import json
from pathlib import Path
from time import perf_counter

from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
from transformers.trainer_callback import PrinterCallback

from .model_setup import load_model
from .preprocessing import make_data_collator


def compute_metrics(prediction):
    labels = prediction.label_ids
    predicted_labels = prediction.predictions.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, predicted_labels),
        "f1": f1_score(labels, predicted_labels, zero_division=0),
    }


def make_test_trainer(model_dir: Path, tokenizer, batch_size: int):
    """Load a saved checkpoint for test evaluation or prediction."""
    evaluator = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(str(model_dir)),
        args=TrainingArguments(
            output_dir=str(model_dir),
            per_device_eval_batch_size=batch_size,
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
        ),
        processing_class=tokenizer,
        data_collator=make_data_collator(tokenizer),
        compute_metrics=compute_metrics,
    )
    evaluator.remove_callback(PrinterCallback)
    return evaluator


def evaluate_test(model_dir: Path, dataset, tokenizer, batch_size: int):
    """Evaluate a saved checkpoint on the test split."""
    evaluator = make_test_trainer(model_dir, tokenizer, batch_size)
    print(f"Đánh giá trên {len(dataset)} review IMDb…", flush=True)
    return evaluator.evaluate(dataset, metric_key_prefix="test")


def format_tuning_trial(title: str, record: dict) -> str:
    config = record["configuration"]
    learning_rate = f"{config['learning_rate']:.0e}".replace("e-0", "e-")
    lines = [
        f"## {title}",
        "",
        f"Learning rate `{learning_rate}`, batch train {config['train_batch_size']}, "
        f"{config['epochs']:g} epoch.",
        "",
    ]
    if record["status"] == "completed":
        validation = record["validation_metrics"]
        train = record["train_metrics"]
        lines.append(
            f"Validation accuracy **{validation['eval_accuracy']:.2%}**, "
            f"F1 **{validation['eval_f1']:.4f}**, thời gian train **{train['train_runtime']:.2f} giây**. "
            f"Train loss **{train['train_loss']:.4f}**, validation loss **{validation['eval_loss']:.4f}**."
        )
    else:
        lines.append(f"Lượt chạy dừng với lỗi `{record['error'].split(':', 1)[0]}`.")
    if record.get("note"):
        lines.extend(["", record["note"]])
    lines.extend([
        "",
        "<details>",
        "<summary>Xem loss và kết quả theo tiến độ</summary>",
        "",
        "| Bước | Epoch | Train loss | Validation loss | Validation accuracy | Validation F1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    metric_formats = {
        "loss": ".4f", "eval_loss": ".4f", "eval_accuracy": ".2%", "eval_f1": ".4f",
    }
    for entry in record["log_history"]:
        if "loss" in entry or "eval_accuracy" in entry:
            values = [format(entry[key], spec) if key in entry else "—"
                      for key, spec in metric_formats.items()]
            lines.append(f"| {entry['step']} | {entry['epoch']:g} | " + " | ".join(values) + " |")
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def append_tuning_log(path: Path, title: str, record: dict) -> None:
    with path.open("a", encoding="utf-8") as log:
        log.write("\n\n" + format_tuning_trial(title, record) + "\n")


def run_trial(args, model_name, datasets, tokenizer, max_length, log_path, *, title, note, subset_seed):
    """Fine-tune a fresh model and record the last epoch's validation metrics."""
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running",
        "note": note,
        "model": model_name,
        "run_id": run_dir.name,
        "checkpoint": f"checkpoints/experiments/{run_dir.name}",
        "device": str(args.device),
        "configuration": {
            "learning_rate": args.learning_rate,
            "epochs": args.num_train_epochs,
            "train_batch_size": args.per_device_train_batch_size,
            "eval_batch_size": args.per_device_eval_batch_size,
            "optimizer": args.optim.value,
            "scheduler": args.lr_scheduler_type.value,
            "seed": args.seed,
            "max_length": max_length,
        },
        "samples": {name: len(datasets[name]) for name in ("train", "validation")},
        "subset_seed": subset_seed,
    }
    trainer = None
    started_at = perf_counter()
    try:
        set_seed(args.seed)
        trainer = Trainer(
            model=load_model(model_name),
            args=args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["validation"],
            processing_class=tokenizer,
            data_collator=make_data_collator(tokenizer),
            compute_metrics=compute_metrics,
        )
        result = trainer.train()
        validation = next(
            entry for entry in reversed(trainer.state.log_history) if "eval_accuracy" in entry
        )
        trainer.save_model(str(run_dir))
        record.update(status="completed", train_metrics=result.metrics, validation_metrics=validation)
        return record
    except (Exception, KeyboardInterrupt) as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["elapsed_seconds"] = round(perf_counter() - started_at, 2)
        record["log_history"] = trainer.state.log_history if trainer is not None else []
        if record["status"] == "completed":
            (run_dir / "training_metrics.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        append_tuning_log(log_path, title, record)
