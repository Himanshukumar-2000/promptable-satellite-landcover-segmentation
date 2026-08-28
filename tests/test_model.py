import os
import sys
import torch
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import build_model

def test_build_model_unet():
    cfg = {
        "train": {"architecture": "Unet", "encoder": "resnet34", "encoder_weights": None},
        "data": {"num_classes": 5}
    }
    model = build_model(cfg)
    assert isinstance(model, torch.nn.Module)

    dummy_input = torch.randn(2, 3, 128, 128)
    output = model(dummy_input)

    assert output.shape == (2, 5, 128, 128)

def test_build_model_supported_architectures():
    archs = ["Unet", "UnetPlusPlus", "DeepLabV3Plus"]
    for arch in archs:
        cfg = {
            "train": {"architecture": arch, "encoder": "resnet34", "encoder_weights": None},
            "data": {"num_classes": 5}
        }
        model = build_model(cfg).eval()
        dummy_input = torch.randn(2, 3, 128, 128)
        output = model(dummy_input)
        assert output.shape == (2, 5, 128, 128)

def test_build_model_invalid_architecture():
    cfg = {
        "train": {"architecture": "NonExistentArchitecture", "encoder": "resnet34"},
        "data": {"num_classes": 5}
    }
    with pytest.raises(ValueError, match="not supported"):
        build_model(cfg)
