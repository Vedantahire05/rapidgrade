import os
import argparse
import json
from tqdm import tqdm
import torch
import Levenshtein as lev
import pandas as pd
from torch.utils.data import DataLoader

# Make sure these imports match your project structure
from src.ocr.model import EnhancedCRNN
from src.ocr.dataloader import OCRDataset, collate_fn
from src.utils.config import PROCESSED_DATA_DIR, CHECKPOINT_DIR

# --- Character Map Loading ---
def load_idx2char():
    """Loads the idx2char map directly from its JSON file."""
    path = os.path.join(PROCESSED_DATA_DIR, "idx2char.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"idx2char.json not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# --- Greedy Decoding ---
class GreedyDecoder:
    """Decodes the model's output using a simple greedy approach."""
    def __init__(self, idx2char):
        self.idx2char = idx2char
        self.blank_idx = 0  # Assuming <BLANK> is at index 0

    @torch.no_grad()
    def decode(self, logits):
        """
        Converts raw model logits to a list of predicted strings.
        Args:
            logits (torch.Tensor): The output tensor from the model (T, B, C).
        Returns:
            list[str]: A list of decoded text strings for the batch.
        """
        # Get the most likely character index at each time step
        preds = torch.argmax(logits, dim=2)
        # Permute to (Batch, Time) and move to CPU for processing
        preds = preds.permute(1, 0).cpu().numpy()

        decoded_texts = []
        for seq in preds:
            prev = None
            chars = []
            for idx in seq:
                # Collapse repeating characters and remove blanks
                if idx != prev and idx != self.blank_idx:
                    # Look up character using string key
                    chars.append(self.idx2char.get(str(idx), ""))
                prev = idx
            decoded_texts.append("".join(chars))
        return decoded_texts

# --- Metric Calculation ---
def compute_metrics(predictions, targets):
    """Calculates CER, WER, and Accuracy."""
    # Character Error Rate (CER)
    total_cer_dist, total_cer_len = 0, 0
    for p, t in zip(predictions, targets):
        total_cer_dist += lev.distance(p, t)
        total_cer_len += len(t)
    cer = total_cer_dist / max(1, total_cer_len)

    # Word Error Rate (WER)
    total_wer_dist, total_wer_len = 0, 0
    for p, t in zip(predictions, targets):
        p_words, t_words = p.split(), t.split()
        total_wer_dist += lev.distance(" ".join(p_words), " ".join(t_words))
        total_wer_len += len(t_words)
    wer = total_wer_dist / max(1, total_wer_len)

    # Exact Match Accuracy
    correct = sum(1 for p, t in zip(predictions, targets) if p.strip() == t.strip())
    accuracy = correct / max(1, len(targets))

    return cer, wer, accuracy

# --- Main Evaluation Function ---
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load character map
    idx2char = load_idx2char()
    num_classes = len(idx2char)

    # Load model
    print("Loading model...")
    model = EnhancedCRNN(num_classes=num_classes, use_attention=True).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    # Prepare dataset and dataloader
    eval_dataset = OCRDataset(args.csv_path, augment=False)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )

    # Initialize decoder and containers for results
    decoder = GreedyDecoder(idx2char)
    all_predictions = []
    all_targets = []

    # Run evaluation loop
    print("Starting evaluation...")
    with torch.no_grad():
        for imgs, _, _, texts in tqdm(eval_loader, desc="Evaluating"):
            imgs = imgs.to(device)
            logits = model(imgs)

            predictions = decoder.decode(logits)
            all_predictions.extend(predictions)
            all_targets.extend(texts)

    # Compute and print final metrics
    cer, wer, acc = compute_metrics(all_predictions, all_targets)

    print("\n--- Evaluation Complete ---")
    print(f"Character Error Rate (CER): {cer:.4f}")
    print(f"Word Error Rate (WER):      {wer:.4f}")
    print(f"Exact Match Accuracy:       {acc:.4f}")
    print("---------------------------\n")

    # Print a few examples
    print("Example Predictions:")
    for i in range(min(15, len(all_predictions))):
        print(f"  - Pred:   '{all_predictions[i]}'")
        print(f"  - Target: '{all_targets[i]}'")
        print("-" * 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained OCR model.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(CHECKPOINT_DIR, "model_best.pth"),
        help="Path to the trained model checkpoint."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=os.path.join(PROCESSED_DATA_DIR, "val.csv"),
        help="Path to the CSV file for evaluation (e.g., val.csv or test.csv)."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for evaluation."
    )
    args = parser.parse_args()
    main(args) 