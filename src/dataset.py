import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A

class LandCoverDataset(Dataset):
    """
    PyTorch Dataset for Satellite Land-Cover Semantic Segmentation.
    Loads image and mask pairs from specified directories and applies Albumentations transformations.
    """
    def __init__(self, images_dir: str, masks_dir: str, img_size: int = 256, augment: bool = False):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size
        self.augment = augment

        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Images directory not found at: {images_dir}")
        if not os.path.exists(masks_dir):
            raise FileNotFoundError(f"Masks directory not found at: {masks_dir}")

        supported_exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
        image_files = set(f for f in os.listdir(images_dir) if f.lower().endswith(supported_exts))
        mask_files = set(f for f in os.listdir(masks_dir) if f.lower().endswith(supported_exts))

        # Find common filenames between images and masks
        common_files = sorted(list(image_files.intersection(mask_files)))
        if len(common_files) == 0:
            # Fall back to matching by file basename without extension if extensions differ
            img_map = {os.path.splitext(f)[0]: f for f in image_files}
            mask_map = {os.path.splitext(f)[0]: f for f in mask_files}
            common_stems = sorted(list(set(img_map.keys()).intersection(set(mask_map.keys()))))
            self.file_pairs = [(img_map[s], mask_map[s]) for s in common_stems]
        else:
            self.file_pairs = [(f, f) for f in common_files]

        if len(self.file_pairs) == 0:
            raise ValueError(f"No matching image-mask pairs found in {images_dir} and {masks_dir}")

        self.resize_transform = A.Resize(img_size, img_size)
        self.aug_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
        ])

    def __len__(self) -> int:
        return len(self.file_pairs)

    def __getitem__(self, idx: int):
        img_name, mask_name = self.file_pairs[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, mask_name)

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image from {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask from {mask_path}")

        # Apply spatial resize
        resized = self.resize_transform(image=img, mask=mask)
        img, mask = resized["image"], resized["mask"]

        # Apply data augmentation if requested
        if self.augment:
            augmented = self.aug_transform(image=img, mask=mask)
            img, mask = augmented["image"], augmented["mask"]

        # Normalize image to [0, 1] and convert format to CHW
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask.astype(np.int64)).long()

        return img_tensor, mask_tensor
