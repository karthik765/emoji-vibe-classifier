"""Train the Emoji Vibe Classifier model (pure Python Naive Bayes)."""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "mood_samples.csv"
MODEL_PATH = ROOT / "models" / "model.json"
TOKEN_SEPARATORS = "abcdefghijklmnopqrstuvwxyz0123456789' "


def tokenize(message: str) -> List[str]:
    tokens: List[str] = []
    current = []
    for char in message.lower():
        if char in TOKEN_SEPARATORS:
            current.append(char)
        else:
            current.append(" ")
    normalized = "".join(current)
    for chunk in normalized.split():
        tokens.append(chunk)
    return tokens or ["<blank>"]


def load_dataset() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with DATA_PATH.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append((row["text"].strip(), row["label"].strip()))
    return rows


def build_model(dataset: Sequence[Tuple[str, str]]):
    token_counts: Dict[str, Counter] = defaultdict(Counter)
    label_token_totals: Counter = Counter()
    document_counts: Counter = Counter()
    vocabulary: set[str] = set()

    for text, label in dataset:
        tokens = tokenize(text)
        document_counts[label] += 1
        for token in tokens:
            token_counts[label][token] += 1
            label_token_totals[label] += 1
            vocabulary.add(token)

    vocab_size = max(len(vocabulary), 1)
    total_docs = len(dataset)

    priors = {label: document_counts[label] / total_docs for label in document_counts}

    likelihoods: Dict[str, Dict[str, float]] = {}
    default_probs: Dict[str, float] = {}
    for label, counts in token_counts.items():
        denominator = label_token_totals[label] + vocab_size
        default = 1.0 / denominator
        default_probs[label] = default
        likelihoods[label] = {
            token: (count + 1) / denominator for token, count in counts.items()
        }

    return {
        "priors": priors,
        "likelihoods": likelihoods,
        "default_probs": default_probs,
        "labels": sorted(document_counts.keys()),
        "vocab_size": vocab_size,
        "token_totals": dict(label_token_totals),
    }


def predict(model: Dict, text: str) -> str:
    tokens = tokenize(text)
    best_label = None
    best_score = -math.inf
    for label in model["labels"]:
        log_prob = math.log(model["priors"][label])
        likelihoods = model["likelihoods"].get(label, {})
        default = model["default_probs"][label]
        for token in tokens:
            log_prob += math.log(likelihoods.get(token, default))
        if log_prob > best_score:
            best_score = log_prob
            best_label = label
    assert best_label is not None
    return best_label


def evaluate(model: Dict, dataset: Sequence[Tuple[str, str]]) -> None:
    correct = 0
    per_label_total = Counter()
    per_label_correct = Counter()

    for text, label in dataset:
        pred = predict(model, text)
        per_label_total[label] += 1
        if pred == label:
            correct += 1
            per_label_correct[label] += 1

    accuracy = correct / max(len(dataset), 1)
    print(f"Accuracy (train set): {accuracy:.2%}")
    for label in model["labels"]:
        total = per_label_total[label]
        label_acc = per_label_correct[label] / total if total else 0.0
        print(f"  {label:<12} -> {label_acc:.2%} ({per_label_correct[label]}/{total})")


def train() -> None:
    dataset = load_dataset()
    random.seed(42)
    random.shuffle(dataset)
    model = build_model(dataset)
    evaluate(model, dataset)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("w", encoding="utf-8") as fh:
        json.dump(model, fh, indent=2)
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    train()
