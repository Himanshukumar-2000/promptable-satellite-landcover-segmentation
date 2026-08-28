import os
import sys
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

# Ensure project root is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import LandCoverDataset
from src.model import build_model

def compute_segmentation_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> Dict[str, Any]:
    """
    Computes per-class and mean IoU and Dice scores.
    
    Args:
        preds: 1D or 2D array of predicted class indices.
        targets: 1D or 2D array of target ground truth class indices.
        num_classes: Total number of classes.
        
    Returns:
        Dict containing per_class_iou, mean_iou, per_class_dice, mean_dice.
    """
    preds_flat = preds.flatten()
    targets_flat = targets.flatten()

    per_class_iou = []
    per_class_dice = []
    class_support = []

    for c in range(num_classes):
        pred_c = (preds_flat == c)
        target_c = (targets_flat == c)

        tp = np.logical_and(pred_c, target_c).sum()
        fp = np.logical_and(pred_c, np.logical_not(target_c)).sum()
        fn = np.logical_and(np.logical_not(pred_c), target_c).sum()
        support = target_c.sum()

        class_support.append(int(support))

        union = tp + fp + fn
        if union == 0:
            iou = 1.0  # Perfect score if class is absent in both pred and ground truth
            dice = 1.0
        else:
            iou = tp / float(union)
            dice = (2.0 * tp) / float(2.0 * tp + fp + fn)

        per_class_iou.append(float(iou))
        per_class_dice.append(float(dice))

    mean_iou = float(np.mean(per_class_iou))
    mean_dice = float(np.mean(per_class_dice))

    return {
        "per_class_iou": per_class_iou,
        "mean_iou": mean_iou,
        "per_class_dice": per_class_dice,
        "mean_dice": mean_dice,
        "support": class_support
    }

def evaluate_model(config_path: str = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = os.path.join(current_dir, "config.yaml")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    images_dir = os.path.join(project_root, cfg["data"]["images_dir"])
    masks_dir = os.path.join(project_root, cfg["data"]["masks_dir"])
    checkpoint_path = os.path.join(project_root, cfg["inference"]["checkpoint_path"])
    num_classes = cfg["data"]["num_classes"]
    class_names = cfg["data"]["class_names"]

    requested_device = cfg["train"]["device"]
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}. Run training first!")

    model = build_model(cfg)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device).eval()

    dataset = LandCoverDataset(images_dir=images_dir, masks_dir=masks_dir, img_size=cfg["data"]["img_size"], augment=False)
    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(masks.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    results = compute_segmentation_metrics(all_preds, all_targets, num_classes)

    print("\n" + "="*50)
    print("      EVALUATION METRICS REPORT (Land-Cover AI)")
    print("="*50)
    print(f"{'Class ID':<10} {'Class Name':<15} {'IoU':<10} {'Dice':<10} {'Pixel Count':<12}")
    print("-" * 57)
    for c in range(num_classes):
        c_name = class_names[c] if c < len(class_names) else f"Class_{c}"
        iou_val = results["per_class_iou"][c]
        dice_val = results["per_class_dice"][c]
        supp_val = results["support"][c]
        print(f"{c:<10} {c_name:<15} {iou_val:.4f}     {dice_val:.4f}     {supp_val:<12}")
    print("-" * 57)
    print(f"Mean IoU (mIoU): {results['mean_iou']:.4f}")
    print(f"Mean Dice:       {results['mean_dice']:.4f}")
    print("="*50 + "\n")

    return results

if __name__ == "__main__":
    evaluate_model()
