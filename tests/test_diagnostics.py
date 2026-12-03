import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.diagnostics import (
    apply_degradation,
    extract_new_fp_samples,
    run_ab_assignment_diagnostic,
    summarize_gt_pair,
)


def test_degradation_preserves_shape_and_identity_is_exact():
    img = np.full((64, 96, 3), 120, dtype=np.uint8)
    assert np.array_equal(apply_degradation(img, "identity"), img)
    for preset in ("blur_mild", "contrast_moderate", "color_cast_moderate", "combined_mild"):
        out = apply_degradation(img, preset)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_both_empty_is_separated_from_churn():
    empty = {"positives": {}, "cls_scores": [], "ious": []}
    stats = summarize_gt_pair(empty, empty)
    assert stats["both_empty"] is True
    assert stats["churn"] is None and stats["jaccard"] is None

    gt_a = {"positives": {(0, 1, 1): {"score": 0.6, "iou": 0.7}}, "cls_scores": [0.6], "ious": [0.7]}
    gt_b = {"positives": {(0, 1, 2): {"score": 0.4, "iou": 0.5}}, "cls_scores": [0.4], "ious": [0.5]}
    changed = summarize_gt_pair(gt_a, gt_b)
    assert changed["both_empty"] is False
    assert changed["churn"] == pytest.approx(1.0)
    assert changed["lost_rate"] == pytest.approx(1.0)


def test_ab_assignment_identity_has_zero_churn_on_p2_model(dataset, tmp_path):
    from ultralytics import YOLO

    model = YOLO("yolov8n-p2.yaml")
    model.model.names = {i: name for i, name in enumerate(dataset.names)}
    weights_path = tmp_path / "p2_untrained.pt"
    import torch
    torch.save({"model": model.model}, weights_path)

    out_dir = tmp_path / "ab-diag"
    report = run_ab_assignment_diagnostic(
        dataset=dataset,
        weights=weights_path,
        output_dir=out_dir,
        presets=("identity", "blur_moderate"),
        imgsz=64,
        device="cpu",
    )
    identity_stats = report["presets"]["identity"]["overall"]
    assert identity_stats["gt_count"] == 2
    if identity_stats["mean_churn"] is not None:
        assert identity_stats["mean_churn"] == pytest.approx(0.0)
    if identity_stats["mean_lost_rate"] is not None:
        assert identity_stats["mean_lost_rate"] == pytest.approx(0.0)
    assert (out_dir / "ab_gt_assignments.csv").is_file()
    assert (out_dir / "ab_assignment_summary.json").is_file()


def test_extract_new_fp_samples_filters_out_b0_fps(dataset, perfect_predictions, tmp_path):
    shared_fp = {"image_id": 1, "category_id": 0, "bbox": [5.0, 5.0, 15.0, 15.0], "score": 0.6}
    new_fp = {"image_id": 2, "category_id": 1, "bbox": [10.0, 10.0, 12.0, 12.0], "score": 0.45}
    preds_b0 = list(perfect_predictions) + [shared_fp]
    preds_b1 = list(perfect_predictions) + [shared_fp, new_fp]

    out_dir = tmp_path / "fp-review"
    summary = extract_new_fp_samples(
        dataset=dataset,
        preds_b0=preds_b0,
        preds_b1=preds_b1,
        output_dir=out_dir,
        sample_count=10,
    )
    assert summary["total_b1_fps"] == 2
    assert summary["new_b1_fps_count"] == 1
    assert summary["sampled_count"] == 1
    assert summary["new_fp_small_count"] == 1
    assert (out_dir / "fp_review_sample.csv").is_file()
    assert len(list((out_dir / "images").glob("*.jpg"))) == 1
