from typing import Dict, Any
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """
    Builds and returns a semantic segmentation model using segmentation_models_pytorch.
    
    Args:
        cfg: Configuration dictionary containing model, architecture, and class settings.
        
    Returns:
        torch.nn.Module: Instantiated PyTorch segmentation model.
    """
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})

    arch_name = train_cfg.get("architecture", "Unet")
    encoder_name = train_cfg.get("encoder", "resnet34")
    encoder_weights = train_cfg.get("encoder_weights", "imagenet")
    num_classes = data_cfg.get("num_classes", 5)

    if not hasattr(smp, arch_name):
        available_archs = [m for m in dir(smp) if not m.startswith("_") and m[0].isupper()]
        raise ValueError(f"Architecture '{arch_name}' not supported by segmentation_models_pytorch. Available: {available_archs}")

    arch_cls = getattr(smp, arch_name)
    
    model = arch_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )

    return model

if __name__ == "__main__":
    test_cfg = {
        "train": {"architecture": "Unet", "encoder": "resnet34", "encoder_weights": None},
        "data": {"num_classes": 5}
    }
    m = build_model(test_cfg)
    dummy_input = torch.randn(2, 3, 256, 256)
    out = m(dummy_input)
    print(f"Model successfully built! Input shape: {dummy_input.shape}, Output shape: {out.shape}")
