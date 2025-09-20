import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from src.ocr.dataloader import OCRDataset, collate_fn
from src.ocr.model import EnhancedCRNN, load_charset_len
from src.utils.config import PROCESSED_DATA_DIR

def find_lr(model, optimizer, criterion, train_loader, device,
            start_lr=1e-7, end_lr=1.0, num_steps=100):
    """
    Finds an optimal learning rate by training for a few iterations
    and observing the loss. This version is more robust and iterates through the dataloader.
    """
    model.train()
    lr_schedule = np.geomspace(start_lr, end_lr, num_steps)
    losses = []
    lrs = []
    
    # Get an iterator for the dataloader
    data_iter = iter(train_loader)
    
    # The LR finding loop
    for i, lr in enumerate(tqdm(lr_schedule, desc="Finding Learning Rate")):
        # Get next batch, cycling if necessary
        try:
            imgs, labels, lengths, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            imgs, labels, lengths, _ = next(data_iter)

        imgs = imgs.to(device).float()
        labels = labels.to(device)
        lengths = lengths.to(device)

        # Update learning rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Forward pass
        optimizer.zero_grad()
        logits = model(imgs, label_lengths=lengths)
        log_probs = torch.log_softmax(logits, dim=2)
        
        ctc_input_lengths = torch.full(
            size=(logits.size(1),), fill_value=logits.size(0), dtype=torch.long
        ).to(device)
        
        loss = criterion(log_probs, labels, ctc_input_lengths, lengths)

        # Divergence Check (now safer)
        if torch.isnan(loss):
            print("Loss is NaN. Stopping early.")
            break
            
        # Record the very first loss before checking for explosion
        if i == 0:
            best_loss = loss.item()
        
        # If loss explodes, stop
        if loss.item() > 4 * best_loss and i > 10: # Give it a few steps to stabilize
            print("Loss diverged (exploded). Stopping early.")
            break

        # Record valid loss and LR
        losses.append(loss.item())
        lrs.append(lr)
        
        # Update best loss
        if loss.item() < best_loss:
            best_loss = loss.item()

        # Backward pass and step
        loss.backward()
        optimizer.step()
    
    return lrs, losses

def plot_lr_vs_loss(lrs, losses, save_path="lr_finder_plot.png"):
    """Plots the learning rate vs. loss graph."""
    if not lrs or not losses:
        print("No data to plot. The LR finder may have stopped prematurely.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(lrs, losses)
    plt.xscale("log")
    plt.xlabel("Learning Rate")
    plt.ylabel("Loss")
    plt.title("Learning Rate Finder")
    plt.grid(True, which="both", ls="--")
    
    try:
        # Find the point with the steepest drop (max negative gradient)
        # We smooth the losses to get a better gradient estimate
        smoothed_losses = np.convolve(losses, np.ones(10)/10, mode='valid')
        gradients = np.gradient(smoothed_losses)
        best_grad_idx = np.argmin(gradients)
        suggested_lr = lrs[best_grad_idx]
        
        plt.axvline(x=suggested_lr, color='r', linestyle='--', 
                    label=f"Suggested LR (steepest slope): {suggested_lr:.2e}")
        print(f"\n📈 Suggested learning rate: {suggested_lr:.2e}")
    except (ValueError, IndexError):
        print("Could not determine a suggested learning rate.")

    plt.legend()
    plt.savefig(save_path)
    print(f"✅ Plot saved to {save_path}")

def main(args):
    """Main function to run the LR finder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = EnhancedCRNN(
        num_classes=load_charset_len(),
        use_attention=args.use_attention
    ).to(device)

    train_csv_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    if not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"'{train_csv_path}' not found. Please run the re-splitting script first.")

    train_dataset = OCRDataset(train_csv_path, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-7)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    print("Starting LR Finder...")
    # Pass the full data loader
    lrs, losses = find_lr(model, optimizer, criterion, train_loader, device)

    plot_lr_vs_loss(lrs, losses)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learning Rate Finder for Enhanced CRNN")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for the LR finder.")
    parser.add_argument("--use_attention", action="store_true", help="Build the model with the attention mechanism.")
    args = parser.parse_args()
    main(args)