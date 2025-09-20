import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math

# Dataset imports (optional)
try:
    from src.utils.config import PROCESSED_DATA_DIR
    from src.ocr.dataloader import OCRDataset, collate_fn
    from torch.utils.data import DataLoader
    DL_AVAILABLE = True
except Exception:
    DL_AVAILABLE = False

def log_step(msg, tensor=None):
    ts = int(time.time() * 1000)
    if tensor is not None:
        nan_count = torch.isnan(tensor).sum().item()
        inf_count = torch.isinf(tensor).sum().item()
        print(f"[{ts}ms] {msg} | shape: {tensor.shape} | NaNs: {nan_count}, Infs: {inf_count}")
    else:
        print(f"[{ts}ms] {msg}")

def load_charset_len():
    charset_path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
    if not os.path.exists(charset_path):
        raise FileNotFoundError(f"char2idx.json not found at {charset_path}")
    with open(charset_path, "r", encoding="utf-8") as f:
        char2idx = json.load(f)
    return len(char2idx)

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, _, _ = x.size()
        y = self.avg_pool(x).view(B, C)
        y = F.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y)).view(B, C, 1, 1)
        return x * y

class ResidualBlock(nn.Module):
    """ResNet-style residual block with optional SE attention"""
    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.se = SEBlock(out_channels) if use_se else None
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.se:
            out = self.se(out)
            
        out = self.dropout(out)
        out += residual
        return F.relu(out)

class BahdanauAttention(nn.Module):
    """Attention mechanism between CNN features and RNN"""
    def __init__(self, cnn_features, rnn_hidden):
        super().__init__()
        self.W1 = nn.Linear(cnn_features, rnn_hidden, bias=False)
        self.W2 = nn.Linear(rnn_hidden * 2, rnn_hidden, bias=False)  # *2 for bidirectional
        self.V = nn.Linear(rnn_hidden, 1, bias=False)
        
    def forward(self, cnn_features, rnn_hidden):
        # cnn_features: (B, W, C), rnn_hidden: (B, W, H*2)
        scores = self.V(torch.tanh(
            self.W1(cnn_features) + self.W2(rnn_hidden)
        )).squeeze(-1)  # (B, W)
        
        attention_weights = F.softmax(scores, dim=1)
        context = torch.sum(attention_weights.unsqueeze(-1) * cnn_features, dim=1)  # (B, C)
        return context, attention_weights
    
def log_tensor(name, tensor):
    """A detailed logger for tensors."""
    ts = int(time.time() * 1000)
    if not torch.is_tensor(tensor):
        print(f"[{ts}ms] [DEBUG] {name}: Not a tensor")
        return
        
    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()
    
    if nan_count > 0 or inf_count > 0:
        status = f"!!! INVALID -> NaNs: {nan_count}, Infs: {inf_count}"
    else:
        status = f"OK (mean: {tensor.mean():.4f}, std: {tensor.std():.4f})"
        
    print(f"[{ts}ms] [DEBUG] {name:<15} | shape: {str(list(tensor.shape)):<20} | Status: {status}")

class EnhancedCRNN(nn.Module):
    def __init__(self, num_classes, in_channels=1, img_h=32, use_attention=True):
        super().__init__()
        assert img_h == 32, "Input height must be 32"
        self.use_attention = use_attention
        
        # Enhanced CNN backbone with ResNet blocks
        self.cnn = nn.Sequential(
            # Initial conv
            nn.Conv2d(in_channels, 64, 7, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # 32x256 -> 16x128
            
            # ResNet blocks - Stage 1
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 64, stride=1),
            
            # Stage 2
            ResidualBlock(64, 128, stride=(2, 1), use_se=True),  # 16x128 -> 8x128
            ResidualBlock(128, 128, stride=1),
            
            # Stage 3  
            ResidualBlock(128, 256, stride=(2, 1), use_se=True),  # 8x128 -> 4x128
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
            
            # Stage 4
            ResidualBlock(256, 512, stride=(2, 1), use_se=True),  # 4x128 -> 2x128
            ResidualBlock(512, 512, stride=1),
            
            # Final conv to reduce height to 1
            nn.Conv2d(512, 512, kernel_size=(2, 1)),  # 2x128 -> 1x128
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        )

        # Enhanced RNN stack
        rnn_hidden = 256  # Reduced for efficiency
        self.rnn1 = nn.LSTM(512, rnn_hidden, num_layers=1, bidirectional=True, 
                           batch_first=True, dropout=0.0)
        self.rnn2 = nn.LSTM(2*rnn_hidden, rnn_hidden, num_layers=1, bidirectional=True, 
                           batch_first=True, dropout=0.1)
        
        self.rnn_norm = nn.LayerNorm(512) # CHange made by Gemini free
        
        # Attention mechanism
        if self.use_attention:
            self.attention = BahdanauAttention(512, rnn_hidden)
            self.context_proj = nn.Linear(512, rnn_hidden * 2)
        
        self.dropout = nn.Dropout(0.2)
        self.embedding = nn.Linear(2*rnn_hidden, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, label_lengths=None):
        # log_tensor("Input `x`", x)
        
        # 1. CNN Feature Extraction
        features = self.cnn(x)
        # log_tensor("After CNN", features)
        
        # 2. Reshape for RNN
        features = features.squeeze(2).permute(0, 2, 1)
        # log_tensor("After Reshape", features)
        
        # 3. RNN Processing
        rnn_out, _ = self.rnn1(features)
        # log_tensor("After RNN-1", rnn_out)
        rnn_out, _ = self.rnn2(rnn_out)
        # log_tensor("After RNN-2", rnn_out)

        # 4. Normalization
        rnn_out = self.rnn_norm(rnn_out)
        # log_tensor("After LayerNorm", rnn_out)
        
        # 5. Final embedding layer
        logits = self.embedding(rnn_out)
        # log_tensor("After Embedding", logits)
        
        # 6. Stability Clamp
        logits = torch.clamp(logits, min=-50, max=50)
        # log_tensor("After Clamp", logits)
        
        # 7. Transpose for CTC
        logits = logits.permute(1, 0, 2)
        # log_tensor("Final Logits", logits)
    
        return logits

# Backward compatibility alias
CRNN = EnhancedCRNN

def test_forward(batch_from_loader=True, device="cpu"):
    num_classes = load_charset_len()
    model = EnhancedCRNN(num_classes=num_classes).to(device)
    model.eval()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    if batch_from_loader and DL_AVAILABLE:
        try:
            csv_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")
            ds = OCRDataset(csv_path, augment=False)
            loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn)
            imgs, labels, lengths, texts = next(iter(loader))
            imgs = imgs.to(device)
        except Exception as e:
            print(f"Failed to load from dataset: {e}")
            batch_from_loader = False

    if not batch_from_loader:
        imgs = torch.randn(4, 1, 32, 256).to(device)
        lengths = torch.tensor([10, 12, 8, 15], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(imgs, label_lengths=lengths if DL_AVAILABLE else None)
        print(f"[TEST] Logits shape (T,B,C): {logits.shape}")

if __name__ == "__main__":
    test_forward()