import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

# Attempt to import dataset utilities (for test run)
try:
    from src.utils.config import PROCESSED_DATA_DIR
    from src.ocr.dataloader import OCRDataset, collate_fn
    from torch.utils.data import DataLoader
    DL_AVAILABLE = True
except Exception:
    # If import fails, tests will use synthetic data
    DL_AVAILABLE = False


def load_charset_len():
    """Load char2idx.json and return number of classes (including blank)."""
    charset_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "char2idx.json")
    # try PROCESSED_DATA_DIR fallback if package imports worked
    if not os.path.exists(charset_path):
        try:
            from src.utils.config import PROCESSED_DATA_DIR as PDIR
            charset_path = os.path.join(PDIR, "char2idx.json")
        except Exception:
            pass

    if not os.path.exists(charset_path):
        raise FileNotFoundError(f"char2idx.json not found at {charset_path}. Run charset build first.")

    with open(charset_path, "r", encoding="utf-8") as f:
        char2idx = json.load(f)
    # num classes = len(char2idx) (includes <BLANK> mapped to 0)
    return len(char2idx)


class CRNN(nn.Module):
    """
    Compact CRNN:
      - CNN encoder reduces H->1 and produces feature sequence across width
      - BiLSTM layers to model sequence
      - FC to produce per-timestep logits (for CTC)
    Input: (B, 1, H=32, W=256)
    Output: logits (T, B, C) where T = sequence length (time steps)
    """

    def __init__(self, num_classes, in_channels=1, img_h=32):
        super().__init__()
        assert img_h == 32, "This implementation expects input height 32"

        # CNN backbone: keep strides/pooling so height reduces to 1
        # Configuration inspired by common CRNN: conv blocks with pooling
        self.cnn = nn.Sequential(
            # conv1
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),  # H/2,W/2 -> 16 x W/2

            # conv2
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),  # H/4,W/4 -> 8 x W/4

            # conv3
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # H/8, W/4 -> 4 x W/4

            # conv4
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(True),
            nn.BatchNorm2d(512),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(True),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # H/16 -> 2

            # conv5 to reduce H to 1
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),  # kernel 2x2 reduces height
            nn.ReLU(True),
        )
        # After these ops starting from H=32, height should be 1 (check empirically)
        # We will treat width dimension as time steps for RNN. Feature dim = channels

        # Recurrent part
        rnn_hidden = 256
        self.rnn = nn.Sequential(
            nn.LSTM(input_size=512, hidden_size=rnn_hidden, num_layers=1, bidirectional=True, batch_first=True),
            # we'll wrap second layer manually to keep things tidy
        )
        # If you want 2-layer BiLSTM, define another LSTM:
        self.rnn2 = nn.LSTM(input_size=2 * rnn_hidden, hidden_size=rnn_hidden, num_layers=1, bidirectional=True, batch_first=True)

        # final linear: map BiLSTM hidden*2 -> num_classes
        self.embedding = nn.Linear(2 * rnn_hidden, num_classes)

    def forward(self, x):
        """
        x: (B, 1, H=32, W=256)
        returns: logits (T, B, C) suitable for nn.CTCLoss
        """
        B = x.size(0)
        features = self.cnn(x)  # (B, C, H', W')
        # ensure height is 1
        _, c, h, w = features.size()
        if h != 1:
            # try to adapt: global avg pool across height
            features = features.mean(dim=2, keepdim=True)
            _, c, h, w = features.size()

        # remove height dim and permute to (B, W, C)
        features = features.squeeze(2)  # (B, C, W)
        features = features.permute(0, 2, 1)  # (B, W, C) where W is time dimension

        # RNN expects (B, T, feature)
        rnn_out, _ = self.rnn(features)      # (B, W, 2*rnn_hidden)
        rnn_out, _ = self.rnn2(rnn_out)      # (B, W, 2*rnn_hidden)

        # Project to classes (apply linear per time-step)
        logits = self.embedding(rnn_out)     # (B, W, num_classes)

        # For CTC loss we need (T, N, C)
        logits = logits.permute(1, 0, 2)     # (W, B, num_classes)
        return logits


# ---------------------------
# Quick test routine
# ---------------------------
def test_forward(batch_from_loader=True, device="cpu"):
    num_classes = load_charset_len()
    model = CRNN(num_classes=num_classes).to(device)
    model.eval()

    # Get a batch
    if batch_from_loader and DL_AVAILABLE:
        try:
            # try to load a small DataLoader from train split
            csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "train.csv")
            # fallback to config if available
            if not os.path.exists(csv_path):
                from src.utils.config import PROCESSED_DATA_DIR
                csv_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")

            ds = OCRDataset(csv_path, transform=None, augment=False)
            loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn)
            imgs, labels, lengths = next(iter(loader))
            imgs = imgs.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            print(f"[TEST] Loaded batch from dataset: imgs {imgs.shape}, labels {labels.shape}, lengths {lengths}")
        except Exception as e:
            print(f"[TEST] Failed to load real batch ({e}), falling back to synthetic.")
            batch_from_loader = False

    if not batch_from_loader:
        # synthetic batch: B=4, (4,1,32,256)
        imgs = torch.randn(4, 1, 32, 256).to(device)
        # synthetic labels: concatenated sequences and lengths
        labels = torch.tensor([1,2,3, 4,5,6,7, 8,9], dtype=torch.long).to(device)  # dummy
        lengths = torch.tensor([3,4,2], dtype=torch.long).to(device)
        print(f"[TEST] Synthetic batch created: imgs {imgs.shape}")

    with torch.no_grad():
        logits = model(imgs)  # (T, B, C)
        print(f"[TEST] Logits shape (T, B, C): {logits.shape}")
        # Create input_lengths (time dimension for each sample)
        T_len = logits.size(0)
        input_lengths = torch.full(size=(logits.size(1),), fill_value=T_len, dtype=torch.long)

        # CTCLoss expects logits in (T, B, C) and targets (concatenated), lengths
        ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
        # Ensure labels and lengths are valid; if synthetic mismatch, skip loss
        try:
            loss = ctc_loss(F.log_softmax(logits, dim=2), labels, input_lengths, lengths)
            print(f"[TEST] CTCLoss computed: {loss.item():.4f}")
        except Exception as e:
            print(f"[TEST] CTCLoss computation failed: {e}")


if __name__ == "__main__":
    # Run a quick test on CPU
    test_forward()
