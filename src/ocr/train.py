import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import pandas as pd
import Levenshtein as lev

from src.ocr.dataset import generate_csv
from src.ocr.dataloader import OCRDataset, collate_fn
from src.ocr.model import CRNN, load_charset_len
from src.utils.config import PROCESSED_DATA_DIR, CHECKPOINT_DIR

# -------------------------------
# Utility functions
# -------------------------------
def greedy_decode(logits, blank=0):
    pred_labels = torch.argmax(logits, dim=2).permute(1,0)  # B,T
    pred_texts = []
    for p in pred_labels:
        prev = None
        chars = []
        for idx in p.tolist():
            if idx != prev and idx != blank:
                chars.append(idx)
            prev = idx
        pred_texts.append(chars)
    return pred_texts

def compute_cer(pred_seq, target_seq):
    cer_list = []
    for p, t in zip(pred_seq, target_seq):
        p_str = "".join([str(c) for c in p])
        t_str = "".join([str(c) for c in t])
        cer = lev.distance(p_str, t_str) / max(1, len(t_str))
        cer_list.append(cer)
    return sum(cer_list)/len(cer_list)

def compute_wer(pred_seq, target_seq):
    correct, total = 0, 0
    for p, t in zip(pred_seq, target_seq):
        correct += int(p == t)
        total += 1
    return correct / max(1, total)

# -------------------------------
# Training Loop per segment
# -------------------------------
def train_segment(model, optimizer, criterion, train_loader, device, segment_idx, epochs=5):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_pred, all_target = [], []

        for imgs, labels, lengths in tqdm(train_loader, desc=f"[SEG {segment_idx} | Epoch {epoch+1}/{epochs}] Training", leave=False):
            imgs, labels, lengths = imgs.to(device), labels.to(device), lengths.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            T = logits.size(0)
            input_lengths = torch.full(size=(logits.size(1),), fill_value=T, dtype=torch.long).to(device)
            loss = criterion(torch.log_softmax(logits, dim=2), labels, input_lengths, lengths)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            # For simple accuracy logging (optional)
            preds = greedy_decode(logits)
            idx = 0
            for l in lengths.tolist():
                all_target.append(labels[idx:idx+l].tolist())
                idx += l
            all_pred.extend(preds)

        avg_loss = running_loss / len(train_loader)
        cer = compute_cer(all_pred, all_target)
        wer = compute_wer(all_pred, all_target)

        # Save checkpoint after each epoch
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        epoch_ckpt = os.path.join(CHECKPOINT_DIR, f"segment_{segment_idx}_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), epoch_ckpt)

        print(f"[SEG {segment_idx} | Epoch {epoch+1}/{epochs}] "
              f"Train Loss: {avg_loss:.4f} | CER: {cer:.4f} | WER: {wer:.4f} | Checkpoint: {epoch_ckpt}")

# -------------------------------
# Main function
# -------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = load_charset_len()
    model = CRNN(num_classes=num_classes).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Split CSV into segments
    train_csv = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    full_train_df = pd.read_csv(train_csv)
    segment_size = args.segment_size
    segments = [full_train_df.iloc[i:i+segment_size] for i in range(0, len(full_train_df), segment_size)]
    print(f"Total segments: {len(segments)} | Segment size: {segment_size}")

    segment_idx = args.start_segment
    seg_df = segments[segment_idx]

    print(f"\n=== Training Segment {segment_idx} ===")

    seg_csv_path = os.path.join(PROCESSED_DATA_DIR, f"train_segment_{segment_idx}.csv")
    seg_df.to_csv(seg_csv_path, index=False)

    train_dataset = OCRDataset(seg_csv_path, transform=None, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    # Load previous checkpoint if provided
    if args.resume_ckpt:
        model.load_state_dict(torch.load(args.resume_ckpt, map_location=device))
        print(f"[SEG {segment_idx}] Loaded checkpoint: {args.resume_ckpt}")

    # Train the segment
    train_segment(model, optimizer, criterion, train_loader, device, segment_idx, epochs=args.epochs_per_segment)

    print(f"\n[SEG {segment_idx}] Segment training completed. Exit to resume next segment manually.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs_per_segment", type=int, default=5)
    parser.add_argument("--segment_size", type=int, default=5000)
    parser.add_argument("--start_segment", type=int, default=0)
    parser.add_argument("--resume_ckpt", type=str, default=None)
    args = parser.parse_args()

    main(args)
