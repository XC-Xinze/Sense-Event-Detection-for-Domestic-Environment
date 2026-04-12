"""
Ablation study: compare different input feature channels.
  - mel:       Log-Mel only         [B, 1, 128, 626]
  - greenwood: Log-Greenwood only   [B, 1, 128, 626]
  - dual:      Both channels        [B, 2, 128, 626]  (already trained)

Usage:
    python train_ablation.py --model crnn --channels mel
    python train_ablation.py --model crnn --channels greenwood
    python train_ablation.py --model cnn14 --channels mel
    python train_ablation.py --model cnn14 --channels greenwood
"""

import os
import sys
import json
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4.model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5.model_cnn14"))

import pandas as pd

CLASSES = [
    'Alarm_bell_ringing', 'Blender', 'Cat', 'Dog', 'Dishes',
    'Electric_shaver_toothbrush', 'Frying', 'Running_water',
    'Speech', 'Vacuum_cleaner'
]


# ---- Dataset with channel selection support ----
class DesedChannelDataset(Dataset):
    """DesedDataset with channel selection support."""

    def __init__(self, feature_dir, tsv_path, channel_mode="dual",
                 n_frames=626, n_classes=10):
        self.feature_dir = feature_dir
        self.df = pd.read_csv(tsv_path, sep='\t')
        self.n_frames = n_frames
        self.channel_mode = channel_mode

        self.classes_to_idx = {cls: i for i, cls in enumerate(CLASSES)}
        self.filenames = self.df['filename'].unique()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        feat_path = os.path.join(self.feature_dir, fname.replace('.wav', '.npy'))
        feat = np.load(feat_path, mmap_mode='r')  # [2, 128, 626]

        # Channel selection
        if self.channel_mode == "mel":
            feat = feat[0:1]       # [1, 128, 626] -- Log-Mel only
        elif self.channel_mode == "greenwood":
            feat = feat[1:2]       # [1, 128, 626] -- Log-Greenwood only
        # else "dual": keep [2, 128, 626]

        # Build target
        target = np.zeros((self.n_frames, len(CLASSES)))
        file_events = self.df[self.df['filename'] == fname]

        for _, row in file_events.iterrows():
            if row['event_label'] in self.classes_to_idx:
                c_idx = self.classes_to_idx[row['event_label']]
                start_frame = int(row['onset'] * 16000 / 256)
                end_frame = int(row['offset'] * 16000 / 256)
                target[max(0, start_frame):min(self.n_frames, end_frame), c_idx] = 1

        return torch.from_numpy(feat.copy()).float(), torch.from_numpy(target).float()


def build_model(model_type, n_in_channels, pretrained_path=None):
    if model_type == "crnn":
        from crnn import CRNN
        model = CRNN(n_in_channels=n_in_channels)
    elif model_type == "cnn14":
        from cnn14_sed import CNN14_SED
        model = CNN14_SED(n_in_channels=n_in_channels)
        if pretrained_path and os.path.exists(pretrained_path):
            model.load_pretrained(pretrained_path)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for feats, targets in loader:
        feats = feats.to(device)
        targets = targets.to(device)
        preds = model(feats)
        loss = criterion(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * feats.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for feats, targets in loader:
        feats = feats.to(device)
        targets = targets.to(device)
        preds = model(feats)
        loss = criterion(preds, targets)
        total_loss += loss.item() * feats.size(0)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    avg_loss = total_loss / len(loader.dataset)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    binary_preds = (all_preds > 0.5).float()

    tp = (binary_preds * all_targets).sum(dim=(0, 1))
    fp = (binary_preds * (1 - all_targets)).sum(dim=(0, 1))
    fn = ((1 - binary_preds) * all_targets).sum(dim=(0, 1))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_per_class = 2 * precision * recall / (precision + recall + 1e-8)
    macro_f1 = f1_per_class.mean().item()

    return avg_loss, macro_f1, f1_per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["crnn", "cnn14"])
    parser.add_argument("--channels", required=True, choices=["mel", "greenwood", "dual"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    # Path configuration
    train_feature_dir = "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/train/soundscapes"
    train_tsv = "/mnt/data/3.datasets/0.Desed_synt/metadata/train/soundscapes.tsv"
    val_feature_dir = "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/validation/soundscapes"
    val_tsv = "/mnt/data/3.datasets/0.Desed_synt/metadata/validation/soundscapes.tsv"
    pretrained_path = "/mnt/data/1.code/5.model_cnn14/Cnn14_mAP=0.431.pth"

    save_dir = f"/mnt/data/2.logs/{args.model}_{args.channels}"
    os.makedirs(save_dir, exist_ok=True)

    n_in_channels = 1 if args.channels in ["mel", "greenwood"] else 2

    # Save config
    cfg = vars(args)
    cfg["n_in_channels"] = n_in_channels
    cfg["save_dir"] = save_dir
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Experiment: {args.model} + {args.channels} (channels={n_in_channels})")

    # Data
    train_dataset = DesedChannelDataset(train_feature_dir, train_tsv, args.channels)
    val_dataset = DesedChannelDataset(val_feature_dir, val_tsv, args.channels)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # Model
    model = build_model(args.model, n_in_channels, pretrained_path)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_f1 = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_f1, f1_per_class = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_f1": round(val_f1, 5),
            "time": round(elapsed, 1),
        }
        history.append(record)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"F1: {val_f1:.4f} | {elapsed:.1f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_f1": val_f1,
                "val_loss": val_loss,
            }, os.path.join(save_dir, "best_model.pt"))
            print(f"  >>> Best F1={val_f1:.4f}")
            for cls, f1 in zip(CLASSES, f1_per_class):
                print(f"    {cls:<30s} F1={f1:.4f}")

        with open(os.path.join(save_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
    }, os.path.join(save_dir, "last_model.pt"))

    print(f"\nDone. Best F1: {best_f1:.4f}")
    print(f"Saved to: {save_dir}")


if __name__ == "__main__":
    main()
