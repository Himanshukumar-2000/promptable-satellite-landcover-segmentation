import os
import sys
import yaml
import cv2
import numpy as np
import torch
from typing import List, Tuple, Union, Dict, Any

# Ensure project root is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import build_model
from src.utils import colorize_mask, create_overlay

def apply_prompt_filter(raw_mask: np.ndarray, prompt_classes: List[str], class_names: List[str]) -> np.ndarray:
    """
    Applies steerable prompt filtering by masking out classes not present in prompt_classes.
    
    Args:
        raw_mask: 2D numpy array of predicted class indices (H, W).
        prompt_classes: List of class names to retain.
        class_names: Full list of all registered class names.
        
    Returns:
        Filtered 2D mask (H, W) where unselected classes are mapped to background (0).
    """
    if not prompt_classes:
        # If no classes selected, return all zeroes (background)
        return np.zeros_like(raw_mask)

    # Convert prompt class names to class IDs
    allowed_ids = []
    for name in prompt_classes:
        if name in class_names:
            allowed_ids.append(class_names.index(name))

    # Mask out non-allowed class predictions (replace with background ID = 0)
    is_allowed = np.isin(raw_mask, allowed_ids)
    filtered_mask = np.where(is_allowed, raw_mask, 0)
    return filtered_mask

def predict(
    image_input: Union[str, np.ndarray],
    cfg: Dict[str, Any] = None,
    prompt_classes: List[str] = None,
    checkpoint_path: str = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs promptable semantic segmentation inference on an input satellite image.
    
    Args:
        image_input: Path to image file or RGB image numpy array (H, W, 3).
        cfg: Configuration dictionary (if None, loads src/config.yaml).
        prompt_classes: Optional list of class names to highlight/keep.
        checkpoint_path: Optional path to .pth checkpoint file.
        
    Returns:
        Tuple of (resized_rgb_image, filtered_mask, colorized_mask_rgb)
    """
    if cfg is None:
        config_path = os.path.join(current_dir, "config.yaml")
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    # Load image
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Input image not found: {image_input}")
        bgr_img = cv2.imread(image_input)
        if bgr_img is None:
            raise ValueError(f"Failed to read image at: {image_input}")
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    else:
        rgb_img = image_input

    img_size = cfg["data"]["img_size"]
    class_names = cfg["data"]["class_names"]
    class_colors = cfg["data"].get("class_colors", None)

    # Resize image
    resized_rgb = cv2.resize(rgb_img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # Preprocess tensor
    img_tensor = torch.from_numpy(resized_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    # Device setup
    requested_device = cfg["train"]["device"]
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")
    img_tensor = img_tensor.to(device)

    # Load Model
    if checkpoint_path is None:
        checkpoint_path = os.path.join(project_root, cfg["inference"]["checkpoint_path"])

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}. Train the model first!")

    model = build_model(cfg)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device).eval()

    # Predict
    with torch.no_grad():
        logits = model(img_tensor)
        raw_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # Determine prompt classes
    if prompt_classes is None:
        prompt_classes = cfg["inference"].get("prompt_classes", class_names)

    # Filter mask by prompt
    filtered_mask = apply_prompt_filter(raw_mask, prompt_classes, class_names)

    # Colorize mask
    color_mask = colorize_mask(filtered_mask, class_colors)

    return resized_rgb, filtered_mask, color_mask

if __name__ == "__main__":
    config_path = os.path.join(current_dir, "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    images_dir = os.path.join(project_root, cfg["data"]["images_dir"])
    sample_images = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png'))]

    if not sample_images:
        print("No sample images found to run inference test. Run scripts/generate_sample_data.py first.")
        sys.exit(0)

    test_img_path = os.path.join(images_dir, sample_images[0])
    out_dir = os.path.join(project_root, cfg["inference"]["predictions_dir"])
    os.makedirs(out_dir, exist_ok=True)

    print(f"Running promptable prediction on sample image: {test_img_path}")
    rgb, mask, color_mask = predict(test_img_path, cfg=cfg, prompt_classes=["building", "water"])

    overlay = create_overlay(rgb, color_mask, alpha=0.5)

    out_mask_path = os.path.join(out_dir, "sample_prediction_mask.png")
    out_overlay_path = os.path.join(out_dir, "sample_prediction_overlay.png")

    cv2.imwrite(out_mask_path, cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
    cv2.imwrite(out_overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"Saved prediction color mask to: {out_mask_path}")
    print(f"Saved prediction overlay to:    {out_overlay_path}")
