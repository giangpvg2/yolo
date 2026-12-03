import numpy as np
import pytest
import torch

from pipeline.spectral_diagnostics import (
    capture_head_features, grouped_partition, haar_merge, haar_split, probe_report,
    roc_auc, run_spectral_intervention, run_spectral_probe,
)


def test_haar_round_trip_energy_and_band_attenuation():
    generator = torch.Generator().manual_seed(7)
    feature = torch.randn(1, 3, 8, 12, generator=generator)
    bands = haar_split(feature)
    assert torch.allclose(haar_merge(bands), feature, atol=1e-6)
    assert sum(band.square().sum() for band in bands) == pytest.approx(feature.square().sum().item())
    flat = torch.ones(1, 1, 8, 8)
    assert all(torch.count_nonzero(band) == 0 for band in haar_split(flat)[1:])
    attenuated = list(bands)
    attenuated[-1] = torch.zeros_like(attenuated[-1])
    assert not torch.allclose(haar_merge(attenuated), feature)
    with pytest.raises(ValueError, match="even"):
        haar_split(torch.zeros(1, 1, 3, 4))


def test_partition_keeps_scenes_together_and_rejects_single_class():
    rows = [{"holdout_group": str(scene), "is_tp": label} for scene in range(10) for label in (0, 1)]
    train, test = grouped_partition(rows, seed=3)
    assert {rows[i]["holdout_group"] for i in train}.isdisjoint({rows[i]["holdout_group"] for i in test})
    assert grouped_partition(rows, seed=3)[1].tolist() == test.tolist()
    with pytest.raises(ValueError, match="lacks TP or FP"):
        grouped_partition([{**row, "is_tp": 1} for row in rows])


def test_auc_ties_and_missing_class():
    assert roc_auc([0, 1, 1, 0], [0.5] * 4) == 0.5
    assert roc_auc([0, 1, 1, 0], [0, 1, 1, 0]) == 1
    assert roc_auc([1, 1], [0.1, 0.9]) is None


def test_probe_detects_incremental_information_on_held_out_scenes():
    rows = [{"holdout_group": str(scene), "is_tp": label, "score": 0.5,
             "resized_width": 20, "resized_height": 20, "category_id": 0,
             "class_name": "a", "clutter": "Hard Clutter", "pred_coco_small": True}
            for scene in range(20) for label in (0, 1)]
    p3 = np.ones((len(rows), 2))
    spectral = np.array([[row["is_tp"]] for row in rows])
    report = probe_report(rows, p3, spectral, class_count=1)
    assert report["probes"]["controls_p3"]["roc_auc"] == 0.5
    assert report["probes"]["controls_p3_spectral"]["roc_auc"] == 1
    assert report["spectral_delta_auc_ci95"] == [0.5, 0.5]
    assert {row["partition"] for row in rows} == {"fit", "holdout"}


@pytest.fixture
def p2_weights(dataset, tmp_path):
    from ultralytics import YOLO

    yolo = YOLO("yolov8n-p2.yaml")
    yolo.model.names = dict(enumerate(dataset.names))
    weights = tmp_path / "p2.pt"
    torch.save({"model": yolo.model}, weights)
    return weights


def test_spectral_probe_real_model_and_artifacts(dataset, perfect_predictions, p2_weights, tmp_path):
    false_positives = [{"image_id": record["id"], "category_id": 0,
                        "bbox": [5., 5., 10., 10.], "score": 0.4} for record in dataset.records]
    output = tmp_path / "probe"
    report = run_spectral_probe(dataset, p2_weights, perfect_predictions + false_positives,
                                output, imgsz=64, device="cpu")
    assert report["holdout_tp"] == report["holdout_fp"] == 1
    assert report["environment"]["ultralytics"]
    assert (output / "spectral_probe_summary.json").is_file()
    features = np.load(output / "features.npz")
    assert features["spectral"].shape == (4, 8)
    assert np.isfinite(features["p3"]).all()


def test_capture_rejects_no_p2_and_removes_hook_on_error():
    from ultralytics import YOLO

    with pytest.raises(ValueError, match="P2"):
        with capture_head_features(YOLO("yolov8n.yaml").model):
            pass
    model = YOLO("yolov8n-p2.yaml").model
    head = model.model[-1]
    before = len(head._forward_pre_hooks)
    with pytest.raises(RuntimeError, match="intentional"):
        with capture_head_features(model):
            raise RuntimeError("intentional")
    assert len(head._forward_pre_hooks) == before


def test_intervention_real_model_identity_control(dataset, p2_weights, tmp_path):
    report = run_spectral_intervention(dataset, p2_weights, tmp_path / "intervention",
                                       imgsz=64, max_images=2, device="cpu", scales=(1.0, 0.0))
    assert set(report["conditions"]) == {"baseline", "identity", "HH_0"}
    assert report["identity_max_feature_error"] < 1e-5
    baseline = (tmp_path / "intervention/baseline/predictions.json").read_text()
    identity = (tmp_path / "intervention/identity/predictions.json").read_text()
    assert baseline == identity
