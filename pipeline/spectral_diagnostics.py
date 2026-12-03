"""Development-only P2/P3 probes; these diagnostics do not train a detector."""

from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
from pathlib import Path
import random

import cv2
import numpy as np

from pipeline.data import write_json
from pipeline.diagnostics import letterbox_image_and_boxes, load_loss_and_model, prediction_digest
from pipeline.evaluation import count_errors, evaluation_groups, validate_predictions


def provenance(weights):
    return {
        "weights": str(weights),
        "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
        "code_sha256": {str(path.relative_to(Path(__file__).resolve().parent.parent)):
                        hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__).resolve(), Path(__file__).resolve().with_name("diagnostics.py"))},
        "environment": {name: importlib.metadata.version(name)
                        for name in ("ultralytics", "torch", "torchvision", "numpy")},
    }


def haar_split(feature):
    """Orthonormal 2D Haar on aligned 2x2 cells; no padding or interpolation."""
    if feature.shape[-2] % 2 or feature.shape[-1] % 2:
        raise ValueError("Haar requires even spatial dimensions")
    a, b = feature[..., ::2, ::2], feature[..., ::2, 1::2]
    c, d = feature[..., 1::2, ::2], feature[..., 1::2, 1::2]
    return ((a + b + c + d) / 2, (a - b + c - d) / 2,
            (a + b - c - d) / 2, (a - b - c + d) / 2)


def haar_merge(bands):
    import torch

    ll, lh, hl, hh = bands
    out = torch.empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2),
                      device=ll.device, dtype=ll.dtype)
    out[..., ::2, ::2] = (ll + lh + hl + hh) / 2
    out[..., ::2, 1::2] = (ll - lh + hl - hh) / 2
    out[..., 1::2, ::2] = (ll + lh - hl - hh) / 2
    out[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return out


@contextmanager
def capture_head_features(model):
    """Copy inputs before Detect mutates them (8.3) or consumes them (8.4)."""
    captured = {}
    head = model.model[-1]
    strides = [int(value) for value in head.stride.tolist()]
    if 4 not in strides or 8 not in strides:
        raise ValueError("H-F requires a checkpoint with both P2/stride 4 and P3/stride 8 Detect inputs")

    def capture(module, args):
        captured.clear()
        captured.update({stride: feat.detach().clone() for stride, feat in zip(strides, args[0])
                         if stride in (4, 8)})

    handle = head.register_forward_pre_hook(capture)
    try:
        yield captured
    finally:
        handle.remove()


def _roi(feature, xyxy, imgsz):
    """Outward quantization of letterboxed pixel boxes, including sub-cell boxes."""
    height, width = feature.shape[-2:]
    x1, y1, x2, y2 = xyxy
    left = int(np.clip(np.floor(x1 * width / imgsz), 0, width - 1))
    top = int(np.clip(np.floor(y1 * height / imgsz), 0, height - 1))
    right = int(np.clip(np.ceil(x2 * width / imgsz), left + 1, width))
    bottom = int(np.clip(np.ceil(y2 * height / imgsz), top + 1, height))
    return feature[0, :, top:bottom, left:right]


def roi_features(p3, bands, xyxy, imgsz):
    import torch

    context = _roi(p3, xyxy, imgsz)
    p3_stats = torch.cat((context.mean((1, 2)), context.std((1, 2), correction=0)))
    energy = torch.stack([_roi(band, xyxy, imgsz).square().mean() for band in bands])
    spectral = torch.cat((torch.log1p(energy), energy / energy.sum().clamp_min(1e-12)))
    return p3_stats.cpu().numpy(), spectral.cpu().numpy()


def grouped_partition(rows, holdout_fraction=0.3, seed=0):
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between zero and one")
    groups = sorted({row["holdout_group"] for row in rows})
    if len(groups) < 2:
        raise ValueError("At least two independent image/scene groups are required")
    random.Random(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * holdout_fraction)))
    held_out = set(groups[:count])
    train = np.array([i for i, row in enumerate(rows) if row["holdout_group"] not in held_out])
    test = np.array([i for i, row in enumerate(rows) if row["holdout_group"] in held_out])
    for name, indices in (("fit", train), ("holdout", test)):
        if len({rows[i]["is_tp"] for i in indices}) < 2:
            raise ValueError(f"{name} partition lacks TP or FP; use more images, not a label-selected split")
    return train, test


def roc_auc(labels, scores):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    positives = labels.sum()
    if positives == 0 or positives == len(labels):
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[labels].sum() - positives * (positives + 1) / 2)
                 / (positives * (len(labels) - positives)))


def _fit_probe(features, labels, train, test, l2=0.01):
    """Fixed L2 logistic probe; fit normalization and coefficients using fit rows only."""
    import torch
    import torch.nn.functional as functional

    mean = features[train].mean(axis=0)
    scale = features[train].std(axis=0)
    scale[scale < 1e-6] = 1
    normalized = np.clip((features - mean) / scale, -20, 20)
    fit_x = torch.tensor(normalized[train], dtype=torch.float64)
    fit_y = torch.tensor(labels[train], dtype=torch.float64)
    coefficients = torch.zeros(features.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients, bias], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = functional.binary_cross_entropy_with_logits(fit_x @ coefficients + bias, fit_y)
        loss = loss + l2 * coefficients.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        scores = torch.sigmoid(torch.tensor(normalized[test], dtype=torch.float64) @ coefficients + bias)
    return scores.numpy()


def probe_report(rows, p3, spectral, class_count, seed=0, holdout_fraction=0.3):
    train, test = grouped_partition(rows, holdout_fraction, seed)
    labels = np.array([row["is_tp"] for row in rows], dtype=float)
    controls = np.array([[row["score"], np.log1p(row["resized_width"]),
                          np.log1p(row["resized_height"]),
                          *[float(row["category_id"] == cls) for cls in range(class_count)]] for row in rows])
    feature_sets = {
        "confidence_size_class": controls,
        "controls_p3": np.column_stack((controls, p3)),
        "controls_spectral": np.column_stack((controls, spectral)),
        "controls_p3_spectral": np.column_stack((controls, p3, spectral)),
    }
    scores = {name: _fit_probe(values, labels, train, test) for name, values in feature_sets.items()}
    held_labels = labels[test]
    metrics = {}
    for name, values in scores.items():
        clipped = np.clip(values, 1e-8, 1 - 1e-8)
        metrics[name] = {
            "roc_auc": roc_auc(held_labels, values),
            "log_loss": float(-np.mean(held_labels * np.log(clipped) + (1 - held_labels) * np.log(1 - clipped))),
            "features": feature_sets[name].shape[1],
        }
    subsets = {}
    for axis in ("clutter", "class_name", "pred_coco_small"):
        for value in sorted({str(rows[i][axis]) for i in test}):
            mask = np.array([str(rows[i][axis]) == value for i in test])
            subsets[f"{axis}/{value}"] = {
                "count": int(mask.sum()), "tp": int(held_labels[mask].sum()),
                "roc_auc": {name: roc_auc(held_labels[mask], values[mask]) for name, values in scores.items()},
            }
    small_mask = np.array([bool(rows[i].get("is_tp_small")) or
                           (not rows[i]["is_tp"] and rows[i]["pred_coco_small"]) for i in test])
    subsets["gt_small_tp_vs_pred_small_fp"] = {
        "count": int(small_mask.sum()), "tp": int(held_labels[small_mask].sum()),
        "roc_auc": {name: roc_auc(held_labels[small_mask], values[small_mask]) for name, values in scores.items()},
    }
    # Paired group bootstrap: all boxes from a sampled image/scene move together.
    grouped = defaultdict(list)
    for local_index, index in enumerate(test):
        grouped[rows[index]["holdout_group"]].append(local_index)
    group_ids = sorted(grouped)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(200):
        indices = np.concatenate([grouped[group_ids[index]] for index in rng.integers(0, len(group_ids), len(group_ids))])
        base = roc_auc(held_labels[indices], scores["controls_p3"][indices])
        full = roc_auc(held_labels[indices], scores["controls_p3_spectral"][indices])
        if base is not None and full is not None:
            deltas.append(full - base)
    report = {
        "fit_boxes": len(train), "holdout_boxes": len(test),
        "fit_groups": len({rows[i]["holdout_group"] for i in train}), "holdout_groups": len(group_ids),
        "holdout_tp": int(held_labels.sum()), "holdout_fp": int(len(test) - held_labels.sum()),
        "probes": metrics, "subsets": subsets,
        "spectral_delta_auc_over_p3": metrics["controls_p3_spectral"]["roc_auc"] - metrics["controls_p3"]["roc_auc"],
        "spectral_delta_auc_ci95": np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None,
        "bootstrap_valid_replicates": len(deltas),
        "probe_protocol": "train-only standardization; fixed L2=0.01; logistic regression; paired group bootstrap=200",
    }
    for i in train:
        rows[i]["partition"] = "fit"
    for local_index, i in enumerate(test):
        rows[i]["partition"] = "holdout"
        for name in scores:
            rows[i][f"probe_{name}"] = float(scores[name][local_index])
    return report


def run_spectral_probe(dataset, weights, predictions, output_dir, groups=None, scene_groups=None,
                       confidence=0.25, match_iou=0.5, imgsz=640, max_images=400,
                       seed=0, device=None, holdout_fraction=0.3):
    import torch

    if dataset.split == "test":
        raise ValueError("D3 probe fitting must use development data, not the locked test split")
    if imgsz <= 0 or imgsz % 32 or (max_images is not None and max_images <= 0):
        raise ValueError("imgsz must be positive and divisible by 32; max_images must be positive")
    if not 0 <= confidence <= 1 or not 0 < match_iou <= 1:
        raise ValueError("Invalid confidence or match_iou")
    truth = dataset.coco()
    validate_predictions(predictions, truth)
    evaluation_groups(dataset, groups)
    if scene_groups is not None and set(scene_groups) != {r["file_name"] for r in dataset.records}:
        raise ValueError("Scene mapping must cover exactly the dataset file_names")
    if scene_groups is not None and any(not isinstance(v, str) or not v for v in scene_groups.values()):
        raise ValueError("Scene IDs must be nonempty strings")
    # Reject scene mappings that split exact duplicates across scenes.
    scenes_by_hash = defaultdict(set)
    for record in dataset.records:
        scenes_by_hash[record["sha256"]].add(scene_groups[record["file_name"]] if scene_groups else record["sha256"])
    if any(len(values) > 1 for values in scenes_by_hash.values()):
        raise ValueError("Exact duplicates cannot belong to different scene groups")
    matched_gt = {m["prediction_index"]: m["gt_id"]
                  for row in count_errors(truth, predictions, confidence, match_iou) for m in row["matches"]}
    annotations = {annotation["id"]: annotation for annotation in truth["annotations"]}
    by_image = defaultdict(list)
    for index, prediction in enumerate(predictions):
        if prediction["score"] >= confidence:
            by_image[prediction["image_id"]].append((index, prediction))
    records = list(dataset.records)
    if max_images is not None and max_images < len(records):
        records = random.Random(seed).sample(records, max_images)
    _, model, _, target_device = load_loss_and_model(weights, device)
    if [model.names[i] for i in range(len(model.names))] != dataset.names:
        raise ValueError("Checkpoint class names/order differ from data YAML")
    rows, p3_features, spectral_features = [], [], []
    with capture_head_features(model) as captured, torch.inference_mode():
        for record in records:
            if not by_image[record["id"]]:
                continue
            image = cv2.imread(str(record["path"]))
            if image is None:
                raise ValueError(f"Unreadable image: {record['path']}")
            canvas, _ = letterbox_image_and_boxes(image, [], imgsz)
            tensor = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy()).to(target_device).float()[None] / 255
            model(tensor)
            bands = haar_split(captured[4])
            new_w = round(record["width"] * min(imgsz / record["width"], imgsz / record["height"]))
            new_h = round(record["height"] * min(imgsz / record["width"], imgsz / record["height"]))
            left, top = round((imgsz - new_w) / 2 - 0.1), round((imgsz - new_h) / 2 - 0.1)
            info = (groups or {}).get("images", {}).get(record["file_name"], {})
            for index, pred in by_image[record["id"]]:
                x, y, width, height = pred["bbox"]
                sx, sy = new_w / record["width"], new_h / record["height"]
                xyxy = (x * sx + left, y * sy + top, (x + width) * sx + left, (y + height) * sy + top)
                context, spectral = roi_features(captured[8], bands, xyxy, imgsz)
                p3_features.append(context)
                spectral_features.append(spectral)
                gt_area = annotations[matched_gt[index]]["area"] if index in matched_gt else None
                rows.append({
                    "prediction_index": index, "image_id": record["id"], "file_name": record["file_name"],
                    "holdout_group": scene_groups[record["file_name"]] if scene_groups else record["sha256"],
                    "is_tp": int(index in matched_gt), "category_id": pred["category_id"],
                    "matched_gt_area": gt_area, "is_tp_small": int(gt_area is not None and gt_area <= 1024),
                    "class_name": dataset.names[pred["category_id"]], "score": pred["score"],
                    "resized_width": width * sx, "resized_height": height * sy,
                    "pred_coco_small": width * height <= 1024, "clutter": info.get("clutter", "Unknown"),
                    "groups_reviewed": info.get("reviewed", False),
                })
    p3_features, spectral_features = np.asarray(p3_features), np.asarray(spectral_features)
    report = probe_report(rows, p3_features, spectral_features, len(dataset.names), seed, holdout_fraction)
    report.update({
        **provenance(weights), "dataset_fingerprint": dataset.fingerprint(), "split": dataset.split,
        "predictions_sha256": prediction_digest(predictions),
        "seed": seed, "imgsz": imgsz, "images_sampled": len(records), "confidence": confidence, "match_iou": match_iou,
        "sampled_file_names": [r["file_name"] for r in records], "holdout_fraction": holdout_fraction,
        "holdout_unit": "scene" if scene_groups else "image SHA256 (exact duplicates grouped)",
        "feature_location": "Detect inputs at stride 4 and 8; Haar P2 uses the same stride-8 grid as P3",
        "spectral_columns": [f"{kind}_{band}" for kind in ("log_energy", "energy_fraction") for band in ("LL", "LH", "HL", "HH")],
        "limitations": ["TP/FP are relative to dataset labels; manual missing-label review remains required",
                        "Image holdout does not establish scene independence without a reviewed scene mapping",
                        "Observational probe scores do not establish causality or module novelty",
                        "Saved prediction source must be this checkpoint, split, imgsz and NMS protocol"],
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "features.npz", p3=p3_features, spectral=spectral_features)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output_dir / "probe_boxes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "spectral_probe_summary.json", report)
    return report


def run_spectral_intervention(dataset, weights, output_dir, groups=None, imgsz=640,
                              max_images=100, seed=0, device=None, scales=(1.0, 0.5, 0.0), band="HH"):
    """Attenuate one band only at Detect's P2 input; P3/P4/P5 remain computed normally."""
    from dataclasses import replace
    import torch
    from ultralytics import YOLO
    from pipeline.evaluation import evaluate

    if dataset.split == "test":
        raise ValueError("D3 interventions must use development data")
    if imgsz <= 0 or imgsz % 32 or max_images <= 0:
        raise ValueError("Use positive max_images and imgsz divisible by 32")
    if band not in ("LL", "LH", "HL", "HH") or not scales or any(not 0 <= value <= 1 for value in scales):
        raise ValueError("Choose one Haar band and attenuation scales in [0,1]")
    evaluation_groups(dataset, groups)
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    records = random.Random(seed).sample(dataset.records, min(max_images, len(dataset.records)))
    selected = replace(dataset, records=records)
    yolo = YOLO(str(weights))
    if [yolo.names[i] for i in range(len(yolo.names))] != dataset.names:
        raise ValueError("Checkpoint class names/order differ from data YAML")
    head = yolo.model.model[-1]
    strides = [int(value) for value in head.stride.tolist()]
    if 4 not in strides:
        raise ValueError("Intervention requires a P2 Detect input")
    p2_index = strides.index(4)
    selected_band = ("LL", "LH", "HL", "HH").index(band)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Each condition uses identical images, NMS and evaluation protocol.
    conditions = [("baseline", None), ("identity", 1.0)]
    conditions += [(f"{band}_{scale:g}", scale) for scale in dict.fromkeys(scales) if scale != 1]
    results, baseline_predictions = {}, None
    identity_max_error = 0.0
    for name, scale in conditions:
        def intervene(module, args):
            nonlocal identity_max_error
            features = list(args[0])
            original = features[p2_index]
            bands = list(haar_split(original))
            bands[selected_band] = bands[selected_band] * scale
            reconstructed = haar_merge(bands)
            if scale == 1:
                error = (original - reconstructed).abs().max().item()
                identity_max_error = max(identity_max_error, error)
                if not torch.allclose(original, reconstructed, atol=1e-5, rtol=1e-5):
                    raise RuntimeError("Haar inverse failed numerical identity control")
            features[p2_index] = reconstructed
            return (features,)

        hook = head.register_forward_pre_hook(intervene) if scale is not None else None
        predictions = []
        try:
            for record in records:
                # File paths stream one image at a time, preserving native image coordinates.
                result = yolo.predict(str(record["path"]), imgsz=imgsz, device=device, rect=False,
                                      conf=0.001, iou=0.7, max_det=300, verbose=False, save=False)[0]
                for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                                           result.boxes.cls.cpu().tolist()):
                    x1, y1, x2, y2 = box
                    if x2 > x1 and y2 > y1:
                        predictions.append({"image_id": record["id"], "category_id": int(cls),
                                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
        finally:
            if hook is not None:
                hook.remove()
        if name == "baseline":
            baseline_predictions = predictions
        if name == "identity":
            if len(predictions) != len(baseline_predictions):
                raise RuntimeError("Identity reconstruction changed NMS detection count")
            for original, reconstructed in zip(baseline_predictions, predictions):
                if (original["image_id"] != reconstructed["image_id"] or
                        original["category_id"] != reconstructed["category_id"] or
                        not np.allclose(original["bbox"], reconstructed["bbox"], atol=1e-3, rtol=1e-5) or
                        abs(original["score"] - reconstructed["score"]) > 1e-5):
                    raise RuntimeError("Identity reconstruction changed post-NMS predictions")
        condition_groups = None
        if groups:
            condition_groups = {**groups, "dataset_fingerprint": selected.fingerprint(),
                                "images": {r["file_name"]: groups["images"][r["file_name"]] for r in records}}
        results[name] = evaluate(selected, predictions, output_dir / name, groups=condition_groups)
    report = {**provenance(weights), "split": dataset.split, "dataset_fingerprint": dataset.fingerprint(),
              "seed": seed, "imgsz": imgsz, "images": len(records), "band": band,
              "sampled_file_names": [r["file_name"] for r in records],
              "identity_max_feature_error": identity_max_error, "conditions": results,
              "scope": "Only P2 Detect input is modified; no propagation into precomputed P3/P4/P5",
              "interpretation": "Exploratory fixed-checkpoint intervention, not a trained-module result"}
    write_json(output_dir / "spectral_intervention_summary.json", report)
    return report
