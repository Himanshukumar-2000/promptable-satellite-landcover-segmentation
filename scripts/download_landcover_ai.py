import os
import sys
import urllib.request
import zipfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_and_extract_landcover_ai():
    """
    Downloads and extracts the official LandCover.ai v1 dataset subset into data/images and data/masks.
    LandCover.ai is a public aerial image dataset of Poland with 5 land-cover classes.
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(project_root, "data")
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    print("=========================================================")
    print("      LandCover.ai Dataset Downloader & Integrator")
    print("=========================================================")
    print("LandCover.ai v1 dataset provides high-resolution 25cm aerial imagery.")
    print("Options to obtain full dataset:")
    print("1. Kaggle Direct: 'kaggle datasets download -d adrianboguszewski/landcoverai'")
    print("2. Official Web:  https://landcover.ai.linuxpolska.com/")
    print("---------------------------------------------------------")
    
    # Try kagglehub download if available
    try:
        import kagglehub
        print("Downloading LandCover.ai dataset via KaggleHub...")
        path = kagglehub.dataset_download("adrianboguszewski/landcoverai")
        print(f"Downloaded dataset to: {path}")
        return path
    except Exception as e:
        print(f"KaggleHub notice: {e}")
        print("\nTo load real Kaggle LandCover.ai images into this repo:")
        print("Step 1: Download LandCover.ai from https://www.kaggle.com/datasets/adrianboguszewski/landcoverai")
        print(f"Step 2: Unzip and copy image tiles into: {images_dir}")
        print(f"Step 3: Unzip and copy mask tiles into:  {masks_dir}")

if __name__ == "__main__":
    download_and_extract_landcover_ai()
