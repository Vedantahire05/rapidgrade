# src/ocr/dataloader.py
import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import cv2
import time
import random
from PIL import Image, ImageFilter, ImageEnhance
import torchvision.transforms as transforms

from src.utils.config import PROCESSED_DATA_DIR

# -------------------------------
# Logging Helper
# -------------------------------
def log_step(msg):
    t_ms = int(time.time() * 1000)
    print(f"[{t_ms}ms] {msg}")

# -------------------------------
# Charset Utilities
# -------------------------------
def load_charset():
    path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"char2idx.json not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def encode_label(label, char2idx):
    return [char2idx.get(c, char2idx.get("<UNK>", 0)) for c in label]

# -------------------------------
# Advanced Augmentation Pipeline
# -------------------------------
class TextAugmentation:
    def __init__(self, prob=0.7):
        self.prob = prob
        
    def apply_random_rotation(self, img, max_angle=3):
        """Apply slight rotation to simulate real document skew"""
        if random.random() > self.prob:
            return img
        angle = random.uniform(-max_angle, max_angle)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        # Calculate new bounds to avoid cropping
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        rotated = cv2.warpAffine(img, M, (new_w, new_h), 
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return rotated
    
    def apply_gaussian_blur(self, img, max_sigma=1.0):
        """Apply blur to simulate camera/scanner defocus"""
        if random.random() > self.prob * 0.5:  # Less frequent
            return img
        sigma = random.uniform(0.3, max_sigma)
        return cv2.GaussianBlur(img, (0, 0), sigma)
    
    def apply_noise(self, img, noise_factor=0.1):
        """Add salt and pepper noise"""
        if random.random() > self.prob * 0.3:  # Less frequent
            return img
        noise = np.random.normal(0, noise_factor * 255, img.shape).astype(np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return noisy
    
    def apply_perspective_transform(self, img, max_warp=0.02):
        """Apply slight perspective distortion"""
        if random.random() > self.prob * 0.4:  # Moderate frequency
            return img
            
        h, w = img.shape[:2]
        
        # Define source points using the standard (w-1, h-1) convention
        src = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        
        # Define destination points by adding random jitter to the source points
        max_dx = w * max_warp
        max_dy = h * max_warp
        
        # Generate random displacements for each corner
        dx1, dy1 = random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy)
        dx2, dy2 = random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy)
        dx3, dy3 = random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy)
        dx4, dy4 = random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy)
        
        dst = np.float32([
            [0 + dx1, 0 + dy1],               # Top-left
            [w - 1 + dx2, 0 + dy2],           # Top-right
            [0 + dx3, h - 1 + dy3],           # Bottom-left
            [w - 1 + dx4, h - 1 + dy4]        # Bottom-right
        ])
        
        # Get the perspective transform matrix and warp the image
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img, M, (w, h), 
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return warped
    
    def apply_brightness_contrast(self, img, brightness_factor=0.2, contrast_factor=0.2):
        """Adjust brightness and contrast"""
        if random.random() > self.prob * 0.6:
            return img
            
        # Convert to PIL for easier manipulation
        pil_img = Image.fromarray(img)
        
        # Brightness
        if random.random() < 0.5:
            brightness = random.uniform(1 - brightness_factor, 1 + brightness_factor)
            pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness)
        
        # Contrast  
        if random.random() < 0.5:
            contrast = random.uniform(1 - contrast_factor, 1 + contrast_factor)
            pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)
            
        return np.array(pil_img)
    
    def apply_elastic_deformation(self, img, alpha=10, sigma=3):
        """Apply elastic deformation for more natural text warping"""
        if random.random() > self.prob * 0.2:  # Rare but effective
            return img
            
        h, w = img.shape[:2]
        # Create displacement fields
        dx = np.random.uniform(-1, 1, (h, w)) * alpha
        dy = np.random.uniform(-1, 1, (h, w)) * alpha
        
        # Smooth the displacement fields
        dx = cv2.GaussianBlur(dx, (0, 0), sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), sigma)
        
        # Create coordinate grids
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        
        # Apply deformation
        deformed = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, 
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return deformed
    
    def __call__(self, img):
        """Apply random combination of augmentations"""
        # Apply augmentations in order of increasing distortion
        img = self.apply_brightness_contrast(img)
        img = self.apply_gaussian_blur(img)
        img = self.apply_noise(img)
        img = self.apply_perspective_transform(img)
        img = self.apply_elastic_deformation(img)
        img = self.apply_random_rotation(img)  # Rotation last to avoid border issues
        
        return img

# -------------------------------
# Enhanced OCR Dataset
# -------------------------------
class OCRDataset(Dataset):
    def __init__(self, csv_path, augment=False, max_width=256, aug_prob=0.7):
        self.df = pd.read_csv(csv_path)
        self.augment = augment
        self.char2idx = load_charset()
        self.max_width = max_width
        self.augmentation = TextAugmentation(prob=aug_prob) if augment else None
        
        # Filter out problematic samples
        self._filter_data()
        
    def _filter_data(self):
        """Filter out samples that might hurt training"""
        initial_len = len(self.df)
        
        # Remove empty labels
        self.df = self.df[self.df['label'].str.strip() != '']
        
        # Remove extremely long labels (likely OCR errors in ground truth)
        max_label_length = 50  # Adjust based on your data
        self.df = self.df[self.df['label'].str.len() <= max_label_length]
        
        # Remove labels with mostly special characters (likely noise)
        def has_alphanumeric(text):
            return any(c.isalnum() for c in str(text))
        self.df = self.df[self.df['label'].apply(has_alphanumeric)]
        
        final_len = len(self.df)
        if initial_len != final_len:
            log_step(f"Filtered dataset: {initial_len} -> {final_len} samples "
                    f"({initial_len - final_len} removed)")
        
        # Reset index after filtering
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path, text = row["image_path"], str(row["label"])

        # Load image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            log_step(f"ERROR: Image not found: {img_path}")
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Apply augmentations BEFORE resizing for better quality
        if self.augment and self.augmentation:
            img = self.augmentation(img)

        # Calculate target width maintaining aspect ratio
        h, w = img.shape
        new_w = max(32, int(w * (32.0 / h)))

        # CTC safety: ensure width ≥ label length * reduction_factor
        reduction_factor = 4  # Fixed: matches actual model architecture
        min_w = len(text) * reduction_factor + 8  # +8 for safety margin
        new_w = max(new_w, min_w, 32)
        new_w = min(new_w, self.max_width)

        # Resize image
        img = cv2.resize(img, (new_w, 32), interpolation=cv2.INTER_CUBIC)

        # Enhanced normalization
        img = img.astype(np.float32) / 255.0
        
        # Apply slight contrast enhancement for better feature extraction
        img = np.clip((img - 0.5) * 1.1 + 0.5, 0, 1)  # Subtle contrast boost
        
        # Standard normalization to [-1, 1]
        img = (img - 0.5) / 0.5

        # Pad to fixed width
        final_img = np.zeros((32, self.max_width), dtype=np.float32)
        final_img[:, :img.shape[1]] = img
        final_img = torch.tensor(final_img).unsqueeze(0)

        # Encode label
        encoded = encode_label(text, self.char2idx)
        label_len = len(encoded)

        # Enhanced CTC safety check
        output_timesteps = new_w // reduction_factor
        if label_len >= output_timesteps:  # >= instead of > for extra safety
            log_step(f"WARNING: Label potentially too long for CTC! "
                    f"Text='{text}', LabelLen={label_len}, "
                    f"OutputSteps={output_timesteps}, ImgW={new_w}")
            
            # Optionally truncate very long labels rather than failing
            if label_len > output_timesteps:
                encoded = encoded[:output_timesteps-1]  # Leave room for alignment
                label_len = len(encoded)

        return final_img, torch.tensor(encoded, dtype=torch.long), label_len, text

# -------------------------------
# Enhanced Collate Function
# -------------------------------
def collate_fn(batch):
    imgs, labels, lengths, texts = zip(*batch)
    
    # Stack images
    imgs = torch.stack(imgs)
    
    # Concatenate labels for CTC
    labels = torch.cat(labels)
    
    # Convert lengths to tensor
    lengths = torch.tensor(lengths, dtype=torch.long)
    
    # Keep texts as list for validation
    return imgs, labels, lengths, list(texts)

# -------------------------------
# Utility Functions
# -------------------------------
def analyze_dataset(csv_path):
    """Analyze dataset statistics"""
    df = pd.read_csv(csv_path)
    
    print(f"\n=== Dataset Analysis: {csv_path} ===")
    print(f"Total samples: {len(df)}")
    print(f"Average label length: {df['label'].str.len().mean():.2f}")
    print(f"Max label length: {df['label'].str.len().max()}")
    print(f"Min label length: {df['label'].str.len().min()}")
    
    # Character distribution
    all_text = ' '.join(df['label'].astype(str))
    unique_chars = set(all_text)
    print(f"Unique characters: {len(unique_chars)}")
    
    # Length distribution
    length_dist = df['label'].str.len().value_counts().sort_index()
    print(f"Most common label lengths: {length_dist.head(10).to_dict()}")
    
    return df

if __name__ == "__main__":
    # Test the enhanced dataset
    csv_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    if os.path.exists(csv_path):
        analyze_dataset(csv_path)
        
        # Test augmentation
        dataset = OCRDataset(csv_path, augment=True)
        sample = dataset[0]
        print(f"Sample shape: {sample[0].shape}")
        print(f"Sample label: '{sample[3]}'")
        print(f"Encoded length: {sample[2]}")
    else:
        print(f"Dataset not found at {csv_path}")