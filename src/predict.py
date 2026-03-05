"""Run inference with the Emoji Vibe Classifier."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.json"

EMOJI_MAP = {
    "excited": "🤩",
    "calm": "🌿",
    "tired": "😴",
    "confident": "💪",
    "energized": "⚡",
    "stressed": "😰",
    "happy": "😊",
    "frustrated": "😤",
    "joyful": "🎉",
    "overwhelmed": "😵",
    "accomplished": "🏆",
    "distracted": "🤹",
    "relaxed": "🧘",
    "annoyed": "🙄",
    "creative": "🎨",
    "focused": "🎯",
}


def tokenize(message: str) -> List[str]:
    keep = "abcdefghijklmnopqrstuvwxyz0123456789' "
    cleaned = [ch if ch in keep else " " for ch in message.lower()]
    tokens = "".join(cleaned).split()
    return tokens or ["<blank>"]


def load_model() -> Dict:
    if not MODEL_PATH.exists():
        raise SystemExit(
            "model.json not found. Run `python3 src/train.py` to generate it first."
        )
    with MODEL_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


def score(model: Dict, text: str) -> Dict[str, float]:
    tokens = tokenize(text)
    rows: Dict[str, float] = {}
    for label in model["labels"]:
        log_prob = math.log(model["priors"][label])
        likelihoods = model["likelihoods"].get(label, {})
        default = model["default_probs"][label]
        for token in tokens:
            log_prob += math.log(likelihoods.get(token, default))
        rows[label] = log_prob
    return rows


def predict(model: Dict, text: str) -> str:
    rows = score(model, text)
    return max(rows.items(), key=lambda pair: pair[1])[0]


def run_inference(texts: List[str]) -> None:
    model = load_model()
    for text in texts:
        label = predict(model, text)
        emoji = EMOJI_MAP.get(label, "🤖")
        print(f"{emoji}  {label:12s} | {text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emoji Vibe Classifier")
    parser.add_argument("phrases", metavar="PHRASE", nargs="+", help="text to classify")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args.phrases)
