import torch
from transformers import AutoModelForSequenceClassification


MODEL_NAME = "distilbert-base-uncased"


def load_model(model_name: str = MODEL_NAME):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    model.eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    size_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    print(f"Model: {model_name}; labels={model.config.num_labels}; parameters={params:,}; parameter storage={size_bytes / 1024**2:.1f} MiB")
    return model


def smoke_test(model, tokenizer):
    inputs = tokenizer("A short example movie review.", return_tensors="pt", truncation=True, max_length=256)
    with torch.inference_mode():
        outputs = model(**inputs)
    if tuple(outputs.logits.shape) != (1, 2):
        raise ValueError(f"Expected logits [1, 2], received {tuple(outputs.logits.shape)}")
    print(f"Forward pass OK; logits shape={tuple(outputs.logits.shape)}")
