import os
import sys
import tempfile
import cv2
import numpy as np
import torch
import pytest

# Ensure project root in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import LandCoverDataset

@pytest.fixture
def temp_dataset_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "images")
        mask_dir = os.path.join(tmpdir, "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        # Create 3 dummy image-mask pairs
        for i in range(3):
            fname = f"sample_{i}.png"
            dummy_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            dummy_mask = np.random.randint(0, 5, (100, 100), dtype=np.uint8)

            cv2.imwrite(os.path.join(img_dir, fname), dummy_img)
            cv2.imwrite(os.path.join(mask_dir, fname), dummy_mask)

        yield img_dir, mask_dir

def test_dataset_loading_and_tensors(temp_dataset_dir):
    img_dir, mask_dir = temp_dataset_dir
    ds = LandCoverDataset(img_dir, mask_dir, img_size=128, augment=False)

    assert len(ds) == 3

    img_tensor, mask_tensor = ds[0]

    assert isinstance(img_tensor, torch.Tensor)
    assert isinstance(mask_tensor, torch.Tensor)

    assert img_tensor.shape == (3, 128, 128)
    assert mask_tensor.shape == (128, 128)

    assert img_tensor.dtype == torch.float32
    assert mask_tensor.dtype == torch.int64

    # Check normalization range [0, 1]
    assert img_tensor.min() >= 0.0
    assert img_tensor.max() <= 1.0

def test_dataset_augmentation(temp_dataset_dir):
    img_dir, mask_dir = temp_dataset_dir
    ds = LandCoverDataset(img_dir, mask_dir, img_size=128, augment=True)
    
    img_tensor, mask_tensor = ds[0]
    assert img_tensor.shape == (3, 128, 128)

def test_dataset_invalid_path():
    with pytest.raises(FileNotFoundError):
        LandCoverDataset("/non/existent/path/images", "/non/existent/path/masks")
