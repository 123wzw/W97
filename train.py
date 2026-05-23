import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

from preprocess import clean_code_by_language

from language_support import get_supported_languages


LABELS = {
    "clean_method": 0,
    "long_method": 1,
    "clean_condition": 2,
    "complex_condition": 3,
}
ID2LABEL = {v: k for k, v in LABELS.items()}
NUM_LABELS = len(LABELS)

MODEL_NAME = "microsoft/codebert-base"
MAX_LENGTH = 512
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_samples(data_path: str) -> List[Dict]:
    samples = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def convert_to_unified_labels(samples: List[Dict]) -> List[Dict]:
    unified = []
    for s in samples:
        code = s["code"]
        smell_type = s["smell_type"]
        is_smell = s["label"] == 1

        if smell_type == "long_method":
            label = LABELS["long_method"] if is_smell else LABELS["clean_method"]
        else:
            label = LABELS["complex_condition"] if is_smell else LABELS["clean_condition"]

        unified.append({
            "code": code,
            "label": label,
            "smell_type": smell_type,
            "line_start": s.get("line_start", 0),
            "line_end": s.get("line_end", 0),
            "file": s.get("file", ""),
            "function_name": s.get("function_name", ""),
        })
    return unified


def balance_dataset(samples: List[Dict]) -> List[Dict]:
    by_label = {}
    for s in samples:
        lbl = s["label"]
        by_label.setdefault(lbl, []).append(s)

    min_count = min(len(v) for v in by_label.values())
    print(f"Balancing dataset to {min_count} samples per class")
    for lbl, items in by_label.items():
        print(f"  Class {ID2LABEL[lbl]}: {len(items)} -> {min_count}")

    balanced = []
    for lbl, items in by_label.items():
        balanced.extend(random.sample(items, min_count))
    random.shuffle(balanced)
    return balanced


def build_dataset(samples: List[Dict]) -> DatasetDict:
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    train_data = samples[:n_train]
    val_data = samples[n_train:n_train + n_val]
    test_data = samples[n_train + n_val:]

    def to_hf(data):
        return Dataset.from_dict({
            "code": [s["code"] for s in data],
            "label": [s["label"] for s in data],
            "smell_type": [s["smell_type"] for s in data],
        })

    return DatasetDict({
        "train": to_hf(train_data),
        "validation": to_hf(val_data),
        "test": to_hf(test_data),
    })


def tokenize_batch(batch, tokenizer, language="python"):
    cleaned_codes = [clean_code_by_language(code, language) for code in batch["code"]]
    return tokenizer(
        cleaned_codes,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
        "precision_macro": precision_score(labels, predictions, average="macro"),
        "recall_macro": recall_score(labels, predictions, average="macro"),
    }


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(dataloader, desc="Training"):
        batch = {k: v.to(device) for k, v in batch.items() if k != "smell_type"}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="Evaluating"):
        labels = batch["labels"].to(device)
        batch = {k: v.to(device) for k, v in batch.items() if k != "smell_type"}
        outputs = model(**batch)
        loss = outputs.loss
        total_loss += loss.item()

        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro"),
        "precision_macro": precision_score(all_labels, all_preds, average="macro"),
        "recall_macro": recall_score(all_labels, all_preds, average="macro"),
    }


def train(
    data_path: str,
    output_dir: str,
    model_name: str = MODEL_NAME,
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    balance: bool = True,
    max_samples: int = None,
    language: str = "python",
):
    set_seed(RANDOM_SEED)

    print(f"Loading data from: {data_path}")
    samples = load_samples(data_path)
    print(f"Loaded {len(samples)} raw samples")

    if max_samples and len(samples) > max_samples:
        samples = random.sample(samples, max_samples)
        print(f"Subsampled to {max_samples} samples")

    samples = convert_to_unified_labels(samples)
    print(f"Unified to {len(samples)} samples with {NUM_LABELS} classes")

    if balance:
        samples = balance_dataset(samples)

    dataset = build_dataset(samples)
    print(f"Dataset splits: train={len(dataset['train'])}, "
          f"val={len(dataset['validation'])}, test={len(dataset['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABELS,
    )

    dataset = dataset.map(
        lambda b: tokenize_batch(b, tokenizer, language),
        batched=True,
        remove_columns=["code", "smell_type"],
    )

    dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    train_loader = DataLoader(dataset["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset["validation"], batch_size=batch_size)
    test_loader = DataLoader(dataset["test"], batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_f1 = 0.0
    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_metrics = evaluate(model, val_loader, device)
        print(f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Accuracy: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1_macro']:.4f}")

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  -> Saved best model (F1: {best_f1:.4f})")

    print(f"\n--- Final Evaluation on Test Set ---")
    model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    model.to(device)
    test_metrics = evaluate(model, test_loader, device)
    print(f"Test Loss: {test_metrics['loss']:.4f}, "
          f"Accuracy: {test_metrics['accuracy']:.4f}, "
          f"F1: {test_metrics['f1_macro']:.4f}, "
          f"Precision: {test_metrics['precision_macro']:.4f}, "
          f"Recall: {test_metrics['recall_macro']:.4f}")

    config = {
        "model_name": model_name,
        "language": language,
        "num_labels": NUM_LABELS,
        "id2label": ID2LABEL,
        "label2id": LABELS,
        "max_length": MAX_LENGTH,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "best_f1": best_f1,
        "test_metrics": test_metrics,
    }
    config_path = os.path.join(output_dir, "detector_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"Config saved to: {config_path}")

    return config


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune CodeBERT for Python code smell detection"
    )
    parser.add_argument(
        "--data", required=True, help="Path to training data (JSONL format)"
    )
    parser.add_argument(
        "--output", required=True, help="Directory to save the fine-tuned model"
    )
    parser.add_argument(
        "--model", default=MODEL_NAME, help="Base model name or path"
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--no-balance", action="store_true", help="Disable dataset balancing"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Limit training samples"
    )
    parser.add_argument(
        "--lang", "--language", type=str, default="python",
        choices=get_supported_languages(),
        help="Target language (default: python)"
    )
    args = parser.parse_args()

    train(
        data_path=args.data,
        output_dir=args.output,
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        balance=not args.no_balance,
        max_samples=args.max_samples,
        language=args.lang,
    )


if __name__ == "__main__":
    main()
