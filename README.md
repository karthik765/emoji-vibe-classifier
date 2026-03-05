# Emoji Vibe Classifier

Emoji Vibe Classifier is a tiny daily AI project that tags short phrases with a mood label and emoji. It trains a lightweight Naive Bayes text model on a curated mini dataset and ships with a simple CLI for inference.

## Features
- 📚 Tiny dataset with everyday moods (excited, calm, stressed, etc.)
- 🧠 Pure-Python multinomial Naive Bayes implementation (no heavy deps)
- 📦 Ships a pre-trained `model.json` so you can predict instantly
- 🖥️ Command-line interface for running predictions over arbitrary text
- 🧪 Prints accuracy + per-class metrics when retraining

## Getting Started
```bash
python3 src/train.py            # retrain the model (no extra deps needed)
python3 src/predict.py "Need coffee ASAP"
python3 src/predict.py "Need coffee ASAP" "Beach walk at sunset"
```

## Project Layout
```
emoji-vibe-classifier/
├── data/
│   └── mood_samples.csv
├── models/
│   └── model.json
├── src/
│   ├── predict.py
│   └── train.py
├── README.md
└── requirements.txt
```

## License
MIT
