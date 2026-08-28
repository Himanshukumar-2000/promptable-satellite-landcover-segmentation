import os
import sys
import numpy as np
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.evaluate import compute_segmentation_metrics

def test_compute_segmentation_metrics_perfect_match():
    preds = np.array([[0, 1], [2, 3]], dtype=np.int64)
    targets = np.array([[0, 1], [2, 3]], dtype=np.int64)
    num_classes = 4

    res = compute_segmentation_metrics(preds, targets, num_classes)

    assert pytest.approx(res["mean_iou"]) == 1.0
    assert pytest.approx(res["mean_dice"]) == 1.0
    assert res["per_class_iou"] == [1.0, 1.0, 1.0, 1.0]
    assert res["per_class_dice"] == [1.0, 1.0, 1.0, 1.0]

def test_compute_segmentation_metrics_known_overlap():
    # Class 0: target 4 pixels, pred 2 pixels overlap -> TP=2, FP=0, FN=2 -> IoU = 2/4 = 0.5
    # Class 1: target 0 pixels, pred 2 pixels -> TP=0, FP=2, FN=0 -> IoU = 0/2 = 0.0
    preds = np.array([[0, 0], [1, 1]], dtype=np.int64)
    targets = np.array([[0, 0], [0, 0]], dtype=np.int64)
    num_classes = 2

    res = compute_segmentation_metrics(preds, targets, num_classes)

    assert pytest.approx(res["per_class_iou"][0]) == 0.5
    assert pytest.approx(res["per_class_iou"][1]) == 0.0
    assert res["support"][0] == 4
    assert res["support"][1] == 0
