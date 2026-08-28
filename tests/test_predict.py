import os
import sys
import numpy as np
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import apply_prompt_filter

def test_apply_prompt_filter_basic():
    class_names = ["background", "building", "woodland", "water", "road"]
    # Create raw mask with IDs 0, 1, 2, 3, 4
    raw_mask = np.array([
        [0, 1],
        [2, 3],
        [4, 1]
    ], dtype=np.int64)

    # Prompt only "building" (ID 1) and "water" (ID 3)
    prompt = ["building", "water"]
    filtered = apply_prompt_filter(raw_mask, prompt, class_names)

    expected = np.array([
        [0, 1],
        [0, 3],
        [0, 1]
    ], dtype=np.int64)

    np.testing.assert_array_equal(filtered, expected)

def test_apply_prompt_filter_empty_prompt():
    class_names = ["background", "building", "woodland", "water", "road"]
    raw_mask = np.ones((5, 5), dtype=np.int64)
    filtered = apply_prompt_filter(raw_mask, [], class_names)

    assert np.all(filtered == 0)

def test_apply_prompt_filter_all_prompt():
    class_names = ["background", "building", "woodland", "water", "road"]
    raw_mask = np.array([[0, 1], [2, 3]], dtype=np.int64)
    filtered = apply_prompt_filter(raw_mask, class_names, class_names)

    np.testing.assert_array_equal(filtered, raw_mask)
