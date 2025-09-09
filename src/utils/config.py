import os

# -------------------------------
# Project root (nested rapidgrade_new folder where data/ and src/ exist)
# -------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# -------------------------------
# Paths
# -------------------------------
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw", "dataset")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")  # renamed to match train.py

# Optional: charset path for encoding/decoding labels
CHARSET_PATH = os.path.join(PROCESSED_DATA_DIR, "charset.json")

# -------------------------------
# OCR Hyperparameters
# -------------------------------
IMG_HEIGHT = 32         # image height after resize
IMG_WIDTH = 128         # default width for padding (can dynamically adjust)
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
NUM_WORKERS = 4

# Charset placeholder (will be built from training labels)
CHARSET = ""
