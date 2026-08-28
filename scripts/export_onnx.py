import os
import sys
import yaml
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import build_model

def export_to_onnx(output_path: str = "outputs/checkpoints/model.onnx"):
    config_path = os.path.join(project_root, "src", "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    checkpoint_path = os.path.join(project_root, cfg["inference"]["checkpoint_path"])
    full_output_path = os.path.join(project_root, output_path)
    os.makedirs(os.path.dirname(full_output_path), exist_ok=True)

    print(f"Loading PyTorch checkpoint from: {checkpoint_path}")
    model = build_model(cfg)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    img_size = cfg["data"]["img_size"]
    dummy_input = torch.randn(1, 3, img_size, img_size)

    print(f"Exporting model to ONNX format at: {full_output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        full_output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input_image'],
        output_names=['class_logits'],
        dynamic_axes={
            'input_image': {0: 'batch_size', 2: 'height', 3: 'width'},
            'class_logits': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    print(f"ONNX Model Export Successful! File size: {os.path.getsize(full_output_path) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    export_to_onnx()
