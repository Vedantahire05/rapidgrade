# src/ocr/train.py
import os
import argparse
import time
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import pandas as pd
import Levenshtein as lev
from torch.optim.lr_scheduler import ReduceLROnPlateau, OneCycleLR
from contextlib import nullcontext
import json
import numpy as np
from collections import defaultdict
from src.ocr.dataloader import OCRDataset, collate_fn
from src.ocr.model import EnhancedCRNN, load_charset_len
from src.utils.config import PROCESSED_DATA_DIR, CHECKPOINT_DIR
# -------------------------------
# Logging helper
# -------------------------------
def log_step(msg):
    timestamp = int(time.time() * 1000)
    print(f"[{timestamp}ms] {msg}")
# -------------------------------
# Charset helpers
# -------------------------------
# def load_idx2char():
#     charset_path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
#     if not os.path.exists(charset_path):
#         raise FileNotFoundError(f"char2idx.json not found at {charset_path}")
#     with open(charset_path, "r", encoding="utf-8") as f:
#         char2idx = json.load(f)
#     idx2char = {v: k for k, v in char2idx.items()}
#     return idx2char

# --- THIS IS THE NEW, CORRECT FUNCTION ---
def load_idx2char():
    """Loads the idx2char map directly from its JSON file."""
    path = os.path.join(PROCESSED_DATA_DIR, "idx2char.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"idx2char.json not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        idx2char = json.load(f)
    return idx2char
# -------------------------------
# Enhanced EMA
# -------------------------------
class ModelEMA:
    def __init__(self, model, decay=0.9995, use_attention=True): # <-- ADD use_attention here
        self.ema_model = EnhancedCRNN(
            num_classes=load_charset_len(),
            use_attention=use_attention # <-- AND USE it here
        ).to(next(model.parameters()).device)
        self.ema_model.load_state_dict(model.state_dict())
        self.decay = decay
        self.ema_model.eval()
        self.updates = 0
        log_step("Enhanced EMA model initialized")

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # Bias correction for early training
        bias_correction = 1 - self.decay ** self.updates
        actual_decay = self.decay / bias_correction
        msd = model.state_dict()
        for k, v in self.ema_model.state_dict().items():
            if v.dtype.is_floating_point:
                v *= actual_decay
                v += (1. - actual_decay) * msd[k].detach()
# -------------------------------
# Enhanced Beam Search Decoding
# -------------------------------
class BeamSearchDecoder:
    def __init__(self, idx2char, beam_width=5, blank_idx=0):
        self.idx2char = idx2char
        self.beam_width = beam_width
        self.blank_idx = blank_idx

    def decode_batch(self, logits):
        """
        Simplified beam search decoding for better accuracy
        logits: (T, B, C) - time, batch, classes
        """
        T, B, C = logits.shape
        log_probs = torch.log_softmax(logits, dim=2)
        batch_results = []
        for b in range(B):
            # Get best path for this sample
            best_path = torch.argmax(log_probs[:, b, :], dim=1).cpu().numpy()
            # Apply CTC rules
            decoded = []
            prev = None
            for idx in best_path:
                if idx != prev and idx != self.blank_idx:
                    decoded.append(self.idx2char.get(str(idx), ''))
                prev = idx
            batch_results.append(''.join(decoded))
       
        return batch_results
# -------------------------------
# Enhanced Decoding & Metrics
# -------------------------------
def greedy_decode_to_texts(logits, idx2char, blank_idx=0):
    """Fast greedy decoding for training"""
    preds = torch.argmax(logits, dim=2)
    preds = preds.permute(1, 0).cpu().numpy()
    decoded_texts = []
    for seq in preds:
        prev = None
        chars = []
        for idx in seq.tolist():
            if idx != prev and idx != blank_idx:
                # --- THE FINAL FIX ---
                # Convert integer index to string for dictionary lookup
                # chars.append(idx2char.get(str(idx), ""))
                # chars.append(idx2char.get(idx, ""))
                chars.append(idx2char.get(str(idx), ""))
            prev = idx
        decoded_texts.append("".join(chars))
    return decoded_texts

def compute_cer(pred_texts, target_texts):
    """Character Error Rate"""
    cer_list = []
    for p, t in zip(pred_texts, target_texts):
        if not t:
            continue
        dist = lev.distance(p, t)
        cer = dist / max(1, len(t))
        cer_list.append(cer)
    return sum(cer_list) / max(1, len(cer_list))

def compute_wer(pred_texts, target_texts):
    """Word Error Rate"""
    wer_list = []
    for p, t in zip(pred_texts, target_texts):
        if not t:
            continue
        p_words, t_words = p.split(), t.split()
        dist = lev.distance(" ".join(p_words), " ".join(t_words))
        wer = dist / max(1, len(t_words))
        wer_list.append(wer)
    return sum(wer_list) / max(1, len(wer_list))

def compute_accuracy(pred_texts, target_texts):
    """Exact match accuracy"""
    correct = sum(1 for p, t in zip(pred_texts, target_texts) if p.strip() == t.strip())
    return correct / max(1, len(target_texts))
# -------------------------------
# Training Epoch (Final Full Precision Version)
# -------------------------------
def validate(model, val_loader, criterion, device, idx2char, use_beam_search=False):
    model.eval()
    val_loss = 0.0
    all_preds, all_targets = [], []
    total_valid_batches = 0
    beam_decoder = BeamSearchDecoder(idx2char, beam_width=5) if use_beam_search else None

    with torch.no_grad():
        pbar = tqdm(enumerate(val_loader), total=len(val_loader), desc="Validating", leave=False)
        for step, (imgs, labels, lengths, texts) in pbar:
            imgs = imgs.to(device).float()
            logits = model(imgs)

            # --- FINAL DIAGNOSTIC BLOCK ---
            if step == 0: # Only for the first validation batch
                print("\n\n--- LOGIT PROBABILITY ANALYSIS ---")
                # Get probabilities from logits
                # Logits shape is (T, B, C) -> Time, Batch, Classes
                probs = F.softmax(logits, dim=2)
                
                # Look at the first example in the batch (b=0)
                # and a time step in the middle of the sequence (t=64)
                time_step_probs = probs[64, 0, :]
                
                # Get the probability of the BLANK token (index 0)
                blank_prob = time_step_probs[0]
                print(f"Probability of <BLANK> token at a single time step: {blank_prob.item():.4f}")

                # Get the top 5 most likely tokens
                top5_probs, top5_indices = torch.topk(time_step_probs, 5)
                print("Top 5 most likely tokens (and their probabilities):")
                for i in range(5):
                    idx = top5_indices[i].item()
                    prob = top5_probs[i].item()
                    char = idx2char.get(str(idx), "???")
                    print(f"  - Token {idx} ('{char}'): {prob:.4f}")
                print("------------------------------------\n\n")
            # --- END OF BLOCK ---

            if torch.any(torch.isnan(logits)) or torch.any(torch.isinf(logits)):
                print(f"[DEBUG] Skipping batch {step} due to invalid logits.")
                continue

            # Calculate CTC Loss
            log_probs = F.log_softmax(logits, dim=2)
            input_lengths = torch.full(size=(logits.size(1),), fill_value=logits.size(0), dtype=torch.long)
            loss = criterion(log_probs, labels.to(device), input_lengths.to(device), lengths.to(device))
            val_loss += loss.item()
            total_valid_batches += 1

            if use_beam_search and beam_decoder:
                pred_texts = beam_decoder.decode_batch(logits)
            else:
                pred_texts = greedy_decode_to_texts(logits, idx2char)
                
            all_preds.extend(pred_texts)
            all_targets.extend(texts)
            
            avg_loss = val_loss / max(1, total_valid_batches)
            pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

    avg_val_loss = val_loss / max(1, total_valid_batches)
    cer = compute_cer(all_preds, all_targets) if all_preds else 1.0
    wer = compute_wer(all_preds, all_targets) if all_preds else 1.0
    acc = compute_accuracy(all_preds, all_targets) if all_preds else 0.0

    for i in range(min(3, len(all_preds))):
        log_step(f"Example {i+1}: Pred='{all_preds[i]}' | Target='{all_targets[i]}'")
        
    return avg_val_loss, cer, wer, acc

def train_epoch(model, optimizer, criterion, train_loader, device, scheduler, use_onecycle,
                max_grad_norm, idx2char, ema=None, accum_steps=1, epoch=0):
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []
    num_batches = len(train_loader)
    pbar = tqdm(enumerate(train_loader), total=num_batches, desc=f"Epoch {epoch+1}", leave=False)
    
    optimizer.zero_grad()
    for step, (imgs, labels, lengths, texts) in pbar:
        imgs = imgs.to(device).float()
        labels = labels.to(device)
        lengths = lengths.to(device)

       # --- FINAL DEBUG BLOCK TO CHECK LABELS ---
        if step == 0 and epoch == 0: # This will only run ONCE
            print("\n\n--- DEBUG: CHECKING LABELS ---")
            
            # Decode the integer 'labels' tensor back into a string
            label_chars = [idx2char.get(str(i.item()), "") for i in labels]
            decoded_labels_str = "".join(label_chars)
            
            print(f"Original Text (first example): '{texts[0]}'")
            print(f"Label Tensor Decoded (first 50 chars): '{decoded_labels_str[:50]}...'")
            
            # ADD THIS NEW DIAGNOSTIC BLOCK:
            print("\n--- CHARACTER MAPPING DIAGNOSTIC ---")
            charset_path = os.path.join(PROCESSED_DATA_DIR, "idx2char.json")
            with open(charset_path, "r", encoding="utf-8") as f:
                idx2char_file = json.load(f)
            
            print(f"Token 0 maps to: '{idx2char_file.get('0', 'NOT_FOUND')}'")
            print(f"Token 31 maps to: '{idx2char_file.get('31', 'NOT_FOUND')}'") 
            print(f"Token 58 maps to: '{idx2char_file.get('58', 'NOT_FOUND')}'")
            
            # Test a few label values
            sample_labels = labels[:10]
            print(f"First 10 label indices: {[i.item() for i in sample_labels]}")
            print(f"They map to chars: {[idx2char_file.get(str(i.item()), '???') for i in sample_labels]}")
            print("-" * 50)
            
            print("---------------------------------\n\n")
        # ------------------------------------------

        # No autocast context needed anymore
        logits = model(imgs, label_lengths=lengths)
        input_lengths = torch.full(size=(logits.size(1),), fill_value=logits.size(0),
                                   dtype=torch.long).to(device)
        log_probs = F.log_softmax(logits, dim=2)
        loss = criterion(log_probs, labels, input_lengths, lengths) / accum_steps
        
        # Simple backward pass without scaler
        loss.backward()
        if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            if use_onecycle and scheduler:
                scheduler.step()
            optimizer.zero_grad()
            if ema:
                ema.update(model)

        running_loss += loss.item() * accum_steps
        
        # (The rest of the function for metrics and logging is unchanged)
        if step % 10 == 0:
            with torch.no_grad():
                pred_texts = greedy_decode_to_texts(logits, idx2char)
                all_preds.extend(pred_texts[:4])
                all_targets.extend(texts[:4])
        if step % 20 == 0:
            avg_loss = running_loss / (step + 1)
            pbar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
            })
            
    avg_loss = running_loss / max(1, num_batches)
    cer = compute_cer(all_preds, all_targets) if all_preds else 1.0
    wer = compute_wer(all_preds, all_targets) if all_preds else 1.0
    acc = compute_accuracy(all_preds, all_targets) if all_preds else 0.0
    
    return avg_loss, cer, wer, acc

# -------------------------------
# Enhanced Train Segment
# -------------------------------
# -------------------------------
# Enhanced Train Segment (Corrected)
# -------------------------------
def train_segment(model, optimizer, criterion, scaler, train_csv, val_csv, device, segment_idx,
                  batch_size, epochs, max_grad_norm, ema=None, accum_steps=1,
                  val_interval=10, use_onecycle=False, best_val_cer=float('inf')):
    idx2char = load_idx2char()

    train_loader = DataLoader(
        OCRDataset(train_csv, augment=True, aug_prob=0.8),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )

    val_loader = DataLoader(
        OCRDataset(val_csv, augment=False),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    # In your main() function
    scheduler = OneCycleLR(optimizer, max_lr=1e-3, # Use a higher max learning rate
                       total_steps=len(train_loader) * epochs) if use_onecycle else None
    
    for epoch in range(epochs):
        log_step(f"[SEG {segment_idx} | Epoch {epoch+1}/{epochs}] Starting training")
        train_loss, train_cer, _, train_acc = train_epoch(
        model, optimizer, criterion, train_loader, device,
        scheduler, use_onecycle, max_grad_norm,
        idx2char, ema, accum_steps, epoch
    )
        val_cer, val_wer, val_acc = 1.0, 1.0, 0.0
        if (epoch + 1) % val_interval == 0 or (epoch + 1) == epochs:
            log_step(f"[SEG {segment_idx} | Epoch {epoch+1}] Running validation")

            model.eval() # Switch main model to eval mode

            # Determine which model to use for validation
            if ema:
                # Brute-force sync: Load the entire state of the trained model 
                # into the EMA model. This copies all weights, biases, AND the
                # clean BatchNorm stats, guaranteeing a perfect state for validation.
                ema.ema_model.load_state_dict(model.state_dict())
                val_model_to_test = ema.ema_model
            else:
                val_model_to_test = model
            
            # Run validation
            val_loss, val_cer, val_wer, val_acc = validate(
                val_model_to_test,
                val_loader,
                criterion,
                device,
                idx2char,
                use_beam_search=False
            )

            # VERY IMPORTANT: Set the main model back to train mode
            model.train()
            
            # The EMA model is NEVER put into .train() mode. This was a critical bug.
            if val_cer < best_val_cer:
                best_val_cer = val_cer
                best_path = os.path.join(CHECKPOINT_DIR, "model_best.pth")
                torch.save(val_model_to_test.state_dict(), best_path)
                log_step(f"🎉 New best CER: {val_cer:.4f} -> saved {best_path}")
        log_step(f"[SEG {segment_idx} | Epoch {epoch+1}] "
                 f"Train Loss: {train_loss:.4f} | Train CER: {train_cer:.4f} | Train ACC: {train_acc:.4f} | "
                 f"Val CER: {val_cer:.4f} | Val ACC: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        # Save latest checkpoint at the end of every epoch
        ckpt_path = os.path.join(CHECKPOINT_DIR, "checkpoint_latest.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'ema_state_dict': ema.ema_model.state_dict() if ema else None,
            'best_val_cer': best_val_cer,
        }, ckpt_path)
    return best_val_cer
# -------------------------------
# Main Function
# -------------------------------
# -------------------------------
# Main Function (Corrected)
# -------------------------------
def main(args):
    torch.autograd.set_detect_anomaly(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_step(f"Using device: {device}")
    # --- Setup Model, Optimizer, etc. ---
    num_classes = load_charset_len()
    model = EnhancedCRNN(num_classes=num_classes, use_attention=args.use_attention).to(device)
    log_step(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    # print(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # scaler = GradScaler() if device.type == 'cuda' else None
    scaler = None
    ema = ModelEMA(model, decay=args.ema_decay, use_attention=args.use_attention) if args.use_ema else None
    if args.load_pretrained and os.path.exists(args.load_pretrained):
        log_step(f"Loading pre-trained weights from: {args.load_pretrained}")
        pretrained_dict = torch.load(args.load_pretrained, map_location=device)
        model_dict = model.state_dict()
        # Filter out unexpected keys (like the attention layers)
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False) # strict=False allows partial loading
        log_step(f"Loaded {len(pretrained_dict)} matching layers.")

    # --- Correct location for RESUME LOGIC ---
    best_val_cer = float("inf")
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        log_step(f"Resuming training from checkpoint: {args.resume_ckpt}")
        checkpoint = torch.load(args.resume_ckpt, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if ema and 'ema_state_dict' in checkpoint and checkpoint['ema_state_dict'] is not None:
            ema.ema_model.load_state_dict(checkpoint['ema_state_dict'])
        best_val_cer = checkpoint.get('best_val_cer', float('inf'))
        log_step(f"Resumed successfully. Best CER so far: {best_val_cer:.4f}")

    # --- Data Segmentation and Main Loop ---
    full_train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train.csv"))
    segments = [full_train_df.iloc[i:i+args.segment_size]
                for i in range(0, len(full_train_df), args.segment_size)]
    log_step(f"Total segments: {len(segments)} | Segment size: {args.segment_size}")
    val_csv = os.path.join(PROCESSED_DATA_DIR, "val.csv")
    for seg_idx in range(args.start_segment, len(segments)):
        log_step(f"--- Starting Segment {seg_idx}/{len(segments)-1} ---")
        seg_csv_path = os.path.join(PROCESSED_DATA_DIR, f"train_segment_{seg_idx}.csv")
        # seg_csv_path = val_csv
        segments[seg_idx].to_csv(seg_csv_path, index=False)
        initial_lrs = [args.lr * 0.5, args.lr, args.lr * 2.0]
        for i, param_group in enumerate(optimizer.param_groups):
            param_group['lr'] = initial_lrs[i]

        best_val_cer = train_segment(
            model, optimizer, criterion, scaler,
            train_csv=seg_csv_path, val_csv=val_csv,
            device=device, segment_idx=seg_idx,
            batch_size=args.batch_size, epochs=args.epochs_per_segment,
            max_grad_norm=args.max_grad_norm, ema=ema,
            accum_steps=args.accum_steps, val_interval=args.val_interval,
            use_onecycle=args.use_onecycle, best_val_cer=best_val_cer
        )
        log_step(f"--- Segment {seg_idx} Complete. Best CER so far: {best_val_cer:.4f} ---")
# -------------------------------
# Main Entry Point
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced CRNN Training")
    # Data parameters
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--segment_size", type=int, default=5000)
    parser.add_argument("--start_segment", type=int, default=0)
    # Training parameters
    parser.add_argument("--epochs_per_segment", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--val_interval", type=int, default=10)
    # Model parameters
    parser.add_argument("--use_attention", action="store_true", help="Use attention mechanism")
    parser.add_argument("--use_ema", action="store_true", help="Use EMA")
    parser.add_argument("--ema_decay", type=float, default=0.9995)
    parser.add_argument("--use_onecycle", action="store_true", help="Use OneCycle scheduler")
    # Resume training
    parser.add_argument("--resume_ckpt", type=str, default=None)
    # In the if __name__ == "__main__": block
    parser.add_argument("--load_pretrained", type=str, default=None, help="Path to a pre-trained model to fine-tune")
    args = parser.parse_args()
    main(args) 