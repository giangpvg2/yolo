import json

import pytest

from pipeline.diagnostics import extract_new_fp_samples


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


def test_new_fp_matching_consumes_b0_fp_only_once(dataset, perfect_predictions, tmp_path):
    fp = {"image_id": 1, "category_id": 0, "bbox": [5., 5., 15., 15.], "score": 0.6}
    summary = extract_new_fp_samples(dataset, perfect_predictions + [fp],
                                     perfect_predictions + [fp, dict(fp)], tmp_path)
    assert summary["new_b1_fps_count"] == 1


def test_new_fp_rejects_foreign_image_ids(dataset, tmp_path):
    fp = {"image_id": 999, "category_id": 0, "bbox": [5., 5., 15., 15.], "score": 0.6}
    with pytest.raises(ValueError, match="unknown image_id"):
        extract_new_fp_samples(dataset, [], [fp], tmp_path)


def test_prediction_sidecar_mismatch_is_rejected(dataset, perfect_predictions, tmp_path):
    from pipeline.diagnostics import load_diagnostic_predictions

    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(json.dumps(perfect_predictions))
    (tmp_path / "metrics.json").write_text(json.dumps({"protocol": {
        "dataset_fingerprint": dataset.fingerprint(), "split": "val", "imgsz": 640}}))
    assert load_diagnostic_predictions(predictions_path, dataset, imgsz=640) == perfect_predictions
    with pytest.raises(ValueError, match="imgsz"):
        load_diagnostic_predictions(predictions_path, dataset, imgsz=320)
    (tmp_path / "ground_truth.json").write_text(json.dumps({"images": []}))
    with pytest.raises(ValueError, match="GT sidecar"):
        load_diagnostic_predictions(predictions_path, dataset)
