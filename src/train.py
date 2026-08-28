import os
import sys
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# Add project root directory to path if needed
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import LandCoverDataset
from src.model import build_model

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(current_dir, "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def train_model(config_path: str = None, epochs_override: int = None):
    cfg = load_config(config_path)
    set_seed(cfg.get("train", {}).get("seed", 42))

    # Resolve data and checkpoint paths relative to project root
    images_dir = os.path.join(project_root, cfg["data"]["images_dir"])
    masks_dir = os.path.join(project_root, cfg["data"]["masks_dir"])
    checkpoint_path = os.path.join(project_root, cfg["inference"]["checkpoint_path"])
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Device selection
    requested_device = cfg["train"]["device"]
    if requested_device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Dataset & Loaders
    img_size = cfg["data"]["img_size"]
    val_split = cfg["train"]["val_split"]
    batch_size = cfg["train"]["batch_size"]

    dataset = LandCoverDataset(images_dir=images_dir, masks_dir=masks_dir, img_size=img_size, augment=True)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    if val_size == 0:
        val_size = 1
        train_size = len(dataset) - 1

    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"Dataset loaded: {len(dataset)} total samples ({train_size} train, {val_size} val)")

    # Model & Optimization
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(cfg["train"]["lr"]))

    epochs = epochs_override if epochs_override is not None else cfg["train"]["epochs"]
    best_val_loss = float("inf")

    print(f"Starting training for {epochs} epochs...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for imgs, masks in pbar:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1
            pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / max(train_batches, 1)

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)

        print(f"Epoch [{epoch+1}/{epochs}] Summary -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Model improved! Saved best checkpoint to: {checkpoint_path}")

    print("Training finished successfully!")
    return best_val_loss

if __name__ == "__main__":
    train_model()
