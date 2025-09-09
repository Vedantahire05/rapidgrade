# src/ocr/charset.py

import os
import json
import pandas as pd
from src.utils.config import PROCESSED_DATA_DIR

def build_charset():
    """Build character set from training labels and save mappings."""
    train_csv = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"train.csv not found at {train_csv}")

    # Load training data
    df = pd.read_csv(train_csv)
    labels = df["label"].astype(str).tolist()

    # Collect unique characters
    charset = sorted(set("".join(labels)))
    print(f"[INFO] Found {len(charset)} unique characters")

    # Add CTC blank token at index 0
    char2idx = {"<BLANK>": 0}
    for idx, char in enumerate(charset, start=1):
        char2idx[char] = idx

    idx2char = {idx: char for char, idx in char2idx.items()}

    # Save mappings
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    with open(os.path.join(PROCESSED_DATA_DIR, "char2idx.json"), "w", encoding="utf-8") as f:
        json.dump(char2idx, f, ensure_ascii=False, indent=2)
    with open(os.path.join(PROCESSED_DATA_DIR, "idx2char.json"), "w", encoding="utf-8") as f:
        json.dump(idx2char, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved char2idx.json and idx2char.json in {PROCESSED_DATA_DIR}")
    return char2idx, idx2char


def encode_label(label, char2idx):
    """Convert a string label to a list of integers."""
    return [char2idx[c] for c in label if c in char2idx]


def decode_label(indices, idx2char):
    """Convert list of integers back to string label (ignoring <BLANK>)."""
    return "".join([idx2char[i] for i in indices if i in idx2char and idx2char[i] != "<BLANK>"])


if __name__ == "__main__":
    # Build charset and test encode/decode
    char2idx, idx2char = build_charset()

    # Demo
    sample = "hello"
    encoded = encode_label(sample, char2idx)
    decoded = decode_label(encoded, idx2char)

    print(f"[DEMO] Sample: {sample}")
    print(f"[DEMO] Encoded: {encoded}")
    print(f"[DEMO] Decoded: {decoded}")
