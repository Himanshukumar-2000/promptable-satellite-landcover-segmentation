from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Default RGB Color Map for 5 Land-Cover Classes
DEFAULT_CLASS_COLORS = [
    [0, 0, 0],        # 0: Background (Black)
    [220, 38, 38],    # 1: Building (Red)
    [22, 163, 74],    # 2: Woodland (Green)
    [37, 99, 235],    # 3: Water (Blue)
    [234, 179, 8]     # 4: Road (Yellow)
]

DEFAULT_CLASS_NAMES = ["background", "building", "woodland", "water", "road"]

def colorize_mask(mask: np.ndarray, colors: Optional[List[List[int]]] = None) -> np.ndarray:
    """
    Converts a 2D integer class mask (H, W) into an RGB colorized mask (H, W, 3).
    
    Args:
        mask: 2D numpy array of class indices.
        colors: List of [R, G, B] color values per class ID.
        
    Returns:
        RGB numpy array of shape (H, W, 3) with uint8 datatype.
    """
    if colors is None:
        colors = DEFAULT_CLASS_COLORS

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_idx, color in enumerate(colors):
        color_mask[mask == cls_idx] = color

    return color_mask

def create_overlay(image_rgb: np.ndarray, color_mask_rgb: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Blends an RGB image with a colorized RGB mask.
    
    Args:
        image_rgb: RGB image array (H, W, 3) uint8.
        color_mask_rgb: RGB color mask array (H, W, 3) uint8.
        alpha: Transparency coefficient for mask (0.0 to 1.0).
        
    Returns:
        Blended RGB uint8 image array (H, W, 3).
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    # Only blend on pixels where color mask is non-black (non-background)
    non_bg_mask = np.any(color_mask_rgb > 0, axis=-1, keepdims=True)
    
    blended = np.where(
        non_bg_mask,
        cv2.addWeighted(image_rgb, 1.0 - alpha, color_mask_rgb, alpha, 0),
        image_rgb
    )
    return blended.astype(np.uint8)

def calculate_class_distribution(mask: np.ndarray, class_names: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Calculates pixel coverage count and percentage per land-cover class.
    
    Args:
        mask: 2D numpy array of class predictions.
        class_names: List of class names.
        
    Returns:
        Dictionary mapping class name to {'pixel_count': int, 'percentage': float}.
    """
    total_pixels = mask.size
    distribution = {}

    for idx, name in enumerate(class_names):
        count = int((mask == idx).sum())
        percentage = float((count / total_pixels) * 100.0) if total_pixels > 0 else 0.0
        distribution[name] = {
            "pixel_count": count,
            "percentage": round(percentage, 2)
        }

    return distribution

def plot_comparison(
    image_rgb: np.ndarray,
    filtered_mask: np.ndarray,
    overlay_rgb: np.ndarray,
    class_names: List[str],
    class_colors: Optional[List[List[int]]] = None,
    save_path: Optional[str] = None
):
    """
    Generates a 3-panel comparison figure (Input, Segmented Mask, Overlay) with legend.
    """
    if class_colors is None:
        class_colors = DEFAULT_CLASS_COLORS

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image_rgb)
    axes[0].set_title("Input Satellite Image")
    axes[0].axis("off")

    color_mask = colorize_mask(filtered_mask, class_colors)
    axes[1].imshow(color_mask)
    axes[1].set_title("Promptable Land-Cover Mask")
    axes[1].axis("off")

    axes[2].imshow(overlay_rgb)
    axes[2].set_title("Blended Overlay")
    axes[2].axis("off")

    # Custom legend
    handles = []
    for idx, name in enumerate(class_names):
        if idx < len(class_colors):
            c = [v / 255.0 for v in class_colors[idx]]
            patch = plt.Rectangle((0, 0), 1, 1, color=c, label=name)
            handles.append(patch)

    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()
