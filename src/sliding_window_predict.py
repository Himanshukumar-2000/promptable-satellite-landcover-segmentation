import os
import sys
import yaml
import cv2
import numpy as np
import torch
from typing import Tuple, List, Dict, Any, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import build_model
from src.utils import colorize_mask, create_overlay, apply_prompt_filter if hasattr(sys.modules.get('src.predict', None), 'apply_prompt_filter') else None

def apply_prompt_filter(raw_mask: np.ndarray, prompt_classes: List[str], class_names: List[str]) -> np.ndarray:
    if not prompt_classes:
        return np.zeros_like(raw_mask)
    allowed_ids = [class_names.index(name) for name in prompt_classes if name in class_names]
    is_allowed = np.isin(raw_mask, allowed_ids)
    return np.where(is_allowed, raw_mask, 0)

def sliding_window_inference(
    large_image: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    tile_size: int = 256,
    stride: int = 128,
    num_classes: int = 5
) -> np.ndarray:
    """
    Performs sliding-window inference on large satellite orthophotos (e.g. 4000x4000 px).
    Uses overlapping tiles and window blending to eliminate edge border artifacts.
    """
    h, w, _ = large_image.shape
    
    # Calculate padding to make image divisible by tile_size
    pad_h = (tile_size - (h % tile_size)) % tile_size
    pad_w = (tile_size - (w % tile_size)) % tile_size
    
    padded_img = np.pad(large_image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    ph, pw, _ = padded_img.shape
    
    # Probability map accumulator and weight accumulator
    prob_map = np.zeros((num_classes, ph, pw), dtype=np.float32)
    weight_map = np.zeros((ph, pw), dtype=np.float32)
    
    # Create 2D Gaussian blending window weight
    y, x = np.ogrid[:tile_size, :tile_size]
    cy, cx = tile_size / 2.0, tile_size / 2.0
    sigma = tile_size / 4.0
    gaussian_window = np.exp(-((y - cy)**2 + (x - cx)**2) / (2 * sigma**2)).astype(np.float32)
    
    model.eval()
    
    with torch.no_grad():
        for y in range(0, ph - tile_size + 1, stride):
            for x in range(0, pw - tile_size + 1, stride):
                tile = padded_img[y:y+tile_size, x:x+tile_size]
                tile_tensor = torch.from_numpy(tile.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                
                logits = model(tile_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy() # (num_classes, tile_size, tile_size)
                
                prob_map[:, y:y+tile_size, x:x+tile_size] += probs * gaussian_window
                weight_map[y:y+tile_size, x:x+tile_size] += gaussian_window
                
    # Normalize probabilities by total accumulated weights
    weight_map = np.maximum(weight_map, 1e-6)
    prob_map /= weight_map
    
    # Crop padding and compute final argmax class prediction
    cropped_prob_map = prob_map[:, :h, :w]
    final_mask = np.argmax(cropped_prob_map, axis=0)
    
    return final_mask

def predict_large_orthophoto(
    image_path: str,
    cfg: Dict[str, Any] = None,
    prompt_classes: List[str] = None,
    tile_size: int = 256,
    stride: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inference endpoint for full-resolution satellite orthophotos using sliding-window tiling.
    """
    if cfg is None:
        config_path = os.path.join(current_dir, "config.yaml")
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Could not load image from {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    num_classes = cfg["data"]["num_classes"]
    class_names = cfg["data"]["class_names"]
    class_colors = cfg["data"].get("class_colors", None)

    requested_device = cfg["train"]["device"]
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")

    checkpoint_path = os.path.join(project_root, cfg["inference"]["checkpoint_path"])
    model = build_model(cfg)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)

    print(f"Running sliding-window inference on large satellite image ({rgb.shape[1]}x{rgb.shape[0]} px)...")
    raw_mask = sliding_window_inference(rgb, model, device, tile_size=tile_size, stride=stride, num_classes=num_classes)

    if prompt_classes is None:
        prompt_classes = cfg["inference"].get("prompt_classes", class_names)

    filtered_mask = apply_prompt_filter(raw_mask, prompt_classes, class_names)
    color_mask = colorize_mask(filtered_mask, class_colors)

    return rgb, filtered_mask, color_mask

if __name__ == "__main__":
    print("Sliding Window Inference Module loaded successfully!")
