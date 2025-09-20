# src/ocr/charset.py
import os
import json
import unicodedata
import pandas as pd
from src.utils.config import PROCESSED_DATA_DIR

def normalize_label(text):
    """Normalize text for charset consistency."""
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())
    return text

def build_charset():
    """Build charset from train + val CSVs."""
    files = ["train.csv", "val.csv"]
    all_labels = []

    for fname in files:
        path = os.path.join(PROCESSED_DATA_DIR, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        all_labels.extend(df["label"].astype(str).map(normalize_label).tolist())

    charset = sorted(set("".join(all_labels)))
    print(f"[INFO] Found {len(charset)} unique characters")

    # Add special tokens
    char2idx = {"<BLANK>": 0, "<UNK>": 1}
    for idx, char in enumerate(charset, start=2):
        char2idx[char] = idx

    idx2char = {v: k for k, v in char2idx.items()}

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    with open(os.path.join(PROCESSED_DATA_DIR, "char2idx.json"), "w", encoding="utf-8") as f:
        json.dump(char2idx, f, ensure_ascii=False, indent=2)
    with open(os.path.join(PROCESSED_DATA_DIR, "idx2char.json"), "w", encoding="utf-8") as f:
        json.dump(idx2char, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved charset with {len(char2idx)} tokens")
    return char2idx, idx2char

def encode_label(label, char2idx):
    return [char2idx.get(c, char2idx["<UNK>"]) for c in label]

def decode_label(indices, idx2char):
    return "".join([idx2char[i] for i in indices if i in idx2char and idx2char[i] != "<BLANK>"])

if __name__ == "__main__":
    char2idx, idx2char = build_charset()
    sample = "Hello123"
    encoded = encode_label(sample.lower(), char2idx)
    decoded = decode_label(encoded, idx2char)
    print(f"[DEMO] Sample: {sample}")
    print(f"[DEMO] Encoded: {encoded}")
    print(f"[DEMO] Decoded: {decoded}")
