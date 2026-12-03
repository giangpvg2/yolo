"""Compare detector false positives and render samples for manual label review."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np

from pipeline.data import write_json
from pipeline.evaluation import box_iou, count_errors, evaluation_groups, validate_predictions


def prediction_digest(predictions):
    return hashlib.sha256(json.dumps(predictions, sort_keys=True).encode()).hexdigest()


def load_diagnostic_predictions(path, dataset, imgsz=None):
    """Reject mismatched evaluation sidecars when loading saved COCO predictions."""
    path = Path(path)
    truth_path, metrics_path = path.parent / "ground_truth.json", path.parent / "metrics.json"
    if truth_path.is_file() and json.loads(truth_path.read_text(encoding="utf-8")) != dataset.coco():
        raise ValueError(f"Prediction GT sidecar does not match dataset: {truth_path}")
    if metrics_path.is_file():
        protocol = json.loads(metrics_path.read_text(encoding="utf-8"))["protocol"]
        if protocol["dataset_fingerprint"] != dataset.fingerprint() or protocol["split"] != dataset.split:
            raise ValueError(f"Prediction protocol does not match dataset: {metrics_path}")
        if imgsz is not None and protocol.get("imgsz") != imgsz:
            raise ValueError("Prediction imgsz differs from feature extraction imgsz")
    predictions = json.loads(path.read_text(encoding="utf-8"))
    validate_predictions(predictions, dataset.coco())
    return predictions


def extract_new_fp_samples(
    dataset,
    preds_b0,
    preds_b1,
    output_dir,
    groups=None,
    confidence=0.25,
    match_iou=0.5,
    sample_count=50,
    seed=0,
):
    """Identify B1 false positives that are not matched to GT and not already present in B0 FPs, and render review crops."""
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    truth = dataset.coco()
    validate_predictions(preds_b0, truth)
    validate_predictions(preds_b1, truth)
    evaluation_groups(dataset, groups)
    if not 0 <= confidence <= 1 or not 0 < match_iou <= 1 or sample_count < 0:
        raise ValueError("Invalid confidence, match_iou, or sample_count")

    err_b0 = {row["image_id"]: row for row in count_errors(truth, preds_b0, confidence, match_iou)}
    err_b1 = {row["image_id"]: row for row in count_errors(truth, preds_b1, confidence, match_iou)}

    matched_b0 = {m["prediction_index"] for row in err_b0.values() for m in row["matches"]}
    matched_b1 = {m["prediction_index"] for row in err_b1.values() for m in row["matches"]}

    b0_fps_by_img = defaultdict(list)
    for idx, pred in enumerate(preds_b0):
        if pred["score"] >= confidence and idx not in matched_b0:
            b0_fps_by_img[pred["image_id"]].append(pred)

    gt_by_img = defaultdict(list)
    for ann in truth["annotations"]:
        gt_by_img[ann["image_id"]].append(ann)

    group_map = (groups or {}).get("images", {})
    record_by_id = {r["id"]: r for r in dataset.records}

    new_fps = []
    all_b1_fps = 0
    for idx, pred in sorted(enumerate(preds_b1), key=lambda item: -item[1]["score"]):
        if pred["score"] < confidence or idx in matched_b1:
            continue
        all_b1_fps += 1
        img_id = pred["image_id"]
        candidates = [(box_iou(other["bbox"], pred["bbox"]), other_idx)
                      for other_idx, other in enumerate(b0_fps_by_img[img_id])
                      if other["category_id"] == pred["category_id"]]
        overlap, other_idx = max(candidates, default=(-1, -1))
        if overlap >= match_iou:
            b0_fps_by_img[img_id].pop(other_idx)
            continue
        rec = record_by_id[img_id]
        g_info = group_map.get(rec["file_name"], {})
        area = float(pred["bbox"][2] * pred["bbox"][3])
        new_fps.append({
            "prediction_index": idx,
            "image_id": img_id,
            "file_name": rec["file_name"],
            "category_id": pred["category_id"],
            "class_name": dataset.names[pred["category_id"]],
            "score": round(float(pred["score"]), 4),
            "bbox": [round(float(x), 2) for x in pred["bbox"]],
            "pred_area": round(area, 2),
            "pred_coco_small": area <= 32 ** 2,
            "clutter": g_info.get("clutter", "Unknown"),
            "severity": g_info.get("severity", "Unknown"),
        })

    # Stratified sample across clutter groups for visual inspection.
    buckets = defaultdict(list)
    for item in new_fps:
        buckets[item["clutter"]].append(item)
    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)
    sampled = []
    while len(sampled) < min(sample_count, len(new_fps)):
        progressed = False
        for key in sorted(buckets):
            if buckets[key] and len(sampled) < sample_count:
                sampled.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break

    for rank, item in enumerate(sampled, 1):
        rec = record_by_id[item["image_id"]]
        img = cv2.imread(str(rec["path"]))
        if img is None:
            raise ValueError(f"Unreadable image: {rec['path']}")
        vis = img.copy()
        for ann in gt_by_img[item["image_id"]]:
            gx, gy, gw, gh = [int(round(v)) for v in ann["bbox"]]
            cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 220, 0), 2)
            cv2.putText(vis, dataset.names[ann["category_id"]], (max(0, gx), max(12, gy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
        px, py, pw, ph = item["bbox"]
        x1, y1, x2, y2 = int(round(px)), int(round(py)), int(round(px + pw)), int(round(py + ph))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"NEW FP {item['class_name']} {item['score']:.2f}"
        cv2.putText(vis, label, (max(4, x1), max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        # Render side-by-side full frame + zoomed crop around the FP.
        h, w = img.shape[:2]
        pad = max(64, int(max(pw, ph) * 2.5))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = vis[cy1:cy2, cx1:cx2]
        crop_resized = cv2.resize(crop, (h, h), interpolation=cv2.INTER_NEAREST) if crop.size else vis
        combined = np.hstack([vis, crop_resized])
        out_img = images_dir / f"fp_{rank:03d}_{Path(rec['file_name']).stem}_{item['class_name']}.jpg"
        if not cv2.imwrite(str(out_img), combined):
            raise OSError(f"Could not write review image: {out_img}")
        item["review_image"] = out_img.name
        item["manual_verdict"] = ""  # Fill with: clutter_noise | missing_gt | class_confusion | localization

    if sampled:
        csv_fields = [
            "prediction_index", "image_id", "category_id", "review_image", "file_name", "class_name", "score", "pred_area",
            "pred_coco_small", "clutter", "severity", "bbox", "manual_verdict",
        ]
        with (output_dir / "fp_review_sample.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sampled)

    summary = {
        "dataset_fingerprint": dataset.fingerprint(),
        "predictions_b0_sha256": prediction_digest(preds_b0),
        "predictions_b1_sha256": prediction_digest(preds_b1),
        "split": dataset.split,
        "confidence": confidence,
        "match_iou": match_iou,
        "seed": seed,
        "group_labels": "proposed unless manually reviewed in manifest",
        "total_b1_fps": all_b1_fps,
        "new_b1_fps_count": len(new_fps),
        "sampled_count": len(sampled),
        "by_clutter": dict(Counter(item["clutter"] for item in new_fps)),
        "by_class": dict(Counter(item["class_name"] for item in new_fps)),
        "new_fp_small_count": sum(item["pred_coco_small"] for item in new_fps),
        "sampled_by_clutter": dict(Counter(item["clutter"] for item in sampled)),
    }
    write_json(output_dir / "new_fp_summary.json", summary)
    write_json(output_dir / "new_fp_candidates.json", new_fps)
    return summary
