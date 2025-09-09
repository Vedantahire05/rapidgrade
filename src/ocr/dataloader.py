import os
import json
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
from src.utils.config import PROCESSED_DATA_DIR

# -------------------------------
# Utility functions
# -------------------------------
def load_charset():
    """Load char2idx mapping from processed folder."""
    path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"char2idx.json not found at {path}. Run charset.py first!")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def encode_label(label, char2idx):
    """Encode string label into list of integers."""
    return [char2idx[c] for c in label if c in char2idx]

# -------------------------------
# Dataset class
# -------------------------------
class OCRDataset(Dataset):
    def __init__(self, csv_path, transform=None, augment=False):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.augment = augment
        self.char2idx = load_charset()

        # Augmentations
        self.aug_transform = transforms.Compose([
            transforms.RandomApply([transforms.RandomRotation(degrees=3)], p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=(3, 3))], p=0.3),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path, label = row["image_path"], str(row["label"])

        # Load image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        h, w = img.shape
        # print(f"[LOAD] {img_path} | Original shape: {img.shape}")

        # Resize (height=32, maintain aspect ratio)
        new_w = int(w * (32.0 / h))
        img = cv2.resize(img, (new_w, 32))

        # Augmentations
        img = transforms.ToPILImage()(img)
        if self.augment:
            img = self.aug_transform(img)
            # print("[AUG] Applied augmentation")

        # Convert back to numpy
        img = np.array(img)

        # Normalize [0,1] → [-1,1]
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # mean=0.5, std=0.5

        # Pad/crop width to 256
        final_img = np.zeros((32, 256), dtype=np.float32)
        padded_w = min(256, img.shape[1])
        final_img[:, :padded_w] = img[:, :padded_w]

        # Convert to tensor (C, H, W)
        final_img = torch.tensor(final_img).unsqueeze(0)  # (1, 32, 256)
        # print(f"[FINAL] Tensor shape: {final_img.shape}, Label: {label}")

        # Encode label
        encoded = encode_label(label, self.char2idx)
        label_len = len(encoded)

        return final_img, torch.tensor(encoded, dtype=torch.long), label_len

# -------------------------------
# Collate function
# -------------------------------
def collate_fn(batch):
    imgs, labels, lengths = zip(*batch)

    # Stack images
    imgs = torch.stack(imgs, dim=0)

    # Concatenate labels (for CTC loss format)
    labels = torch.cat(labels, dim=0)

    # Convert lengths to tensor
    lengths = torch.tensor(lengths, dtype=torch.long)

    return imgs, labels, lengths

# -------------------------------
# Debug/test run
# -------------------------------
if __name__ == "__main__":
    train_csv = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    dataset = OCRDataset(train_csv, augment=True)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    for imgs, labels, lengths in loader:
        print(f"\n[Batch] Images: {imgs.shape}, Labels: {labels}, Lengths: {lengths}")
        break
