import os
import sys
import numpy as np
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils import colorize_mask, create_overlay, calculate_class_distribution, DEFAULT_CLASS_COLORS

def test_colorize_mask():
    mask = np.array([
        [0, 1],
        [2, 3]
    ], dtype=np.int64)

    color_mask = colorize_mask(mask, DEFAULT_CLASS_COLORS)
    assert color_mask.shape == (2, 2, 3)
    assert color_mask.dtype == np.uint8

    np.testing.assert_array_equal(color_mask[0, 0], DEFAULT_CLASS_COLORS[0])
    np.testing.assert_array_equal(color_mask[0, 1], DEFAULT_CLASS_COLORS[1])
    np.testing.assert_array_equal(color_mask[1, 0], DEFAULT_CLASS_COLORS[2])
    np.testing.assert_array_equal(color_mask[1, 1], DEFAULT_CLASS_COLORS[3])

def test_create_overlay():
    img = np.full((10, 10, 3), 100, dtype=np.uint8)
    color_mask = np.full((10, 10, 3), 200, dtype=np.uint8)

    blended = create_overlay(img, color_mask, alpha=0.5)
    assert blended.shape == (10, 10, 3)
    assert blended.dtype == np.uint8

def test_calculate_class_distribution():
    class_names = ["bg", "bldg"]
    mask = np.array([[0, 0], [0, 1]], dtype=np.int64)

    dist = calculate_class_distribution(mask, class_names)
    assert dist["bg"]["pixel_count"] == 3
    assert dist["bg"]["percentage"] == 75.0
    assert dist["bldg"]["pixel_count"] == 1
    assert dist["bldg"]["percentage"] == 25.0
