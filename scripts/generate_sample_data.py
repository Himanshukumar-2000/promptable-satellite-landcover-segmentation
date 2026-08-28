import os
import cv2
import numpy as np
import random

def generate_synthetic_satellite_tile(size: int = 256, seed: int = 42) -> tuple:
    """
    Generates a synthetic satellite image tile and matching 5-class segmentation mask.
    Classes:
        0: Background (Field/Soil)
        1: Building (Red/Gray rectangular structures)
        2: Woodland (Dense green organic textures)
        3: Water (Blue river/lake shapes)
        4: Road (Gray/Yellow linear paths)
    """
    np.random.seed(seed)
    random.seed(seed)

    # 1. Start with background terrain (Earth tone / grassy green base)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    base_color = np.array([80 + random.randint(-10, 10), 120 + random.randint(-10, 10), 60 + random.randint(-10, 10)])
    img[:] = base_color
    
    # Add subtle terrain noise
    noise = np.random.randint(-15, 15, (size, size, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    mask = np.zeros((size, size), dtype=np.uint8) # Default 0 = Background

    # 2. Add Woodland regions (Class 2)
    num_forests = random.randint(2, 5)
    for _ in range(num_forests):
        center = (random.randint(30, size - 30), random.randint(30, size - 30))
        axes = (random.randint(25, 55), random.randint(25, 55))
        angle = random.randint(0, 180)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 2, -1)
        # Texture the woodland in RGB
        forest_noise = np.random.randint(-10, 20, (size, size, 3), dtype=np.int16)
        forest_color = np.array([20, 100, 30], dtype=np.uint8)
        woodland_pixels = (mask == 2)
        img[woodland_pixels] = np.clip(forest_color + forest_noise[woodland_pixels], 0, 255).astype(np.uint8)

    # 3. Add Water bodies / Rivers (Class 3)
    if random.random() > 0.3:
        num_points = random.randint(3, 5)
        points = []
        for i in range(num_points):
            pt = (int(i * (size / (num_points - 1))), random.randint(20, size - 20))
            points.append(pt)
        points = np.array(points, np.int32).reshape((-1, 1, 2))
        water_thickness = random.randint(12, 24)
        cv2.polylines(mask, [points], isClosed=False, color=3, thickness=water_thickness)
        water_pixels = (mask == 3)
        water_color = np.array([30, 90, 200], dtype=np.uint8)
        water_noise = np.random.randint(-10, 10, (size, size, 3), dtype=np.int16)
        img[water_pixels] = np.clip(water_color + water_noise[water_pixels], 0, 255).astype(np.uint8)

    # 4. Add Roads (Class 4)
    num_roads = random.randint(1, 3)
    for _ in range(num_roads):
        x1, y1 = random.randint(0, size), 0
        x2, y2 = random.randint(0, size), size
        cv2.line(mask, (x1, y1), (x2, y2), 4, thickness=random.randint(6, 10))
    road_pixels = (mask == 4)
    road_color = np.array([160, 160, 150], dtype=np.uint8)
    img[road_pixels] = road_color

    # 5. Add Buildings (Class 1)
    num_buildings = random.randint(6, 14)
    for _ in range(num_buildings):
        bx = random.randint(10, size - 35)
        by = random.randint(10, size - 35)
        bw = random.randint(12, 28)
        bh = random.randint(12, 28)
        cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 1, -1)
        bldg_color = np.array([random.randint(180, 230), random.randint(50, 90), random.randint(50, 90)], dtype=np.uint8)
        img[by:by+bh, bx:bx+bw] = bldg_color

    return img, mask

def main(num_samples: int = 50, output_dir: str = "data"):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(project_root, output_dir)
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    print(f"Generating {num_samples} synthetic satellite land-cover tile pairs...")
    
    for i in range(num_samples):
        img, mask = generate_synthetic_satellite_tile(size=256, seed=1000 + i)
        fname = f"tile_{i+1:03d}.png"
        
        cv2.imwrite(os.path.join(images_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(masks_dir, fname), mask)

    print(f"Successfully generated {num_samples} image-mask pairs!")
    print(f"Images location: {images_dir}")
    print(f"Masks location:  {masks_dir}")

if __name__ == "__main__":
    main()
