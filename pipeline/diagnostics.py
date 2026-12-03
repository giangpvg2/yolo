"""Diagnostic tools for Gate D3: H-A (A/B assignment stability) and H-F (new FP inspection)."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

from pipeline.data import write_json
from pipeline.evaluation import box_iou, count_errors, evaluation_groups, validate_predictions

DEGRADATION_PRESETS = {
    "identity": {},
    "blur_mild": {"blur_ksize": 3, "blur_sigma": 0.9},
    "blur_moderate": {"blur_ksize": 5, "blur_sigma": 1.6},
    "contrast_mild": {"contrast_alpha": 0.78, "brightness_beta": 10.0},
    "contrast_moderate": {"contrast_alpha": 0.58, "brightness_beta": 20.0},
    "color_cast_mild": {"bgr_scale": (1.06, 1.04, 0.80)},
    "color_cast_moderate": {"bgr_scale": (1.12, 1.08, 0.62)},
    "combined_mild": {"blur_ksize": 3, "blur_sigma": 0.8, "contrast_alpha": 0.82,
                      "brightness_beta": 8.0, "bgr_scale": (1.05, 1.03, 0.82)},
    "combined_moderate": {"blur_ksize": 5, "blur_sigma": 1.3, "contrast_alpha": 0.68,
                          "brightness_beta": 14.0, "bgr_scale": (1.10, 1.06, 0.68)},
}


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


def apply_degradation(image_bgr, preset_name):
    """Apply controlled photometric/blur degradation while preserving image geometry and GT boxes."""
    if preset_name not in DEGRADATION_PRESETS:
        raise ValueError(f"Unknown degradation preset: {preset_name!r}")
    params = DEGRADATION_PRESETS[preset_name]
    if not params:
        return image_bgr.copy()
    out = image_bgr.astype(np.float32)
    if "bgr_scale" in params:
        scale = np.array(params["bgr_scale"], dtype=np.float32).reshape(1, 1, 3)
        out = out * scale
    if "contrast_alpha" in params:
        alpha = float(params["contrast_alpha"])
        beta = float(params.get("brightness_beta", 0.0))
        mean_val = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean_val) * alpha + mean_val + beta
    out = np.clip(out, 0, 255).astype(np.uint8)
    if "blur_ksize" in params:
        k = int(params["blur_ksize"])
        sigma = float(params.get("blur_sigma", 0.0))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma, sigmaY=sigma)
    return out


def letterbox_image_and_boxes(image_bgr, boxes, imgsz=640):
    """Resize and pad an image to (imgsz, imgsz) with stride-32 alignment, returning transformed normalized boxes."""
    h0, w0 = image_bgr.shape[:2]
    scale = min(imgsz / h0, imgsz / w0)
    new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (imgsz - new_w) / 2.0, (imgsz - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if canvas.shape[:2] != (imgsz, imgsz):
        canvas = cv2.resize(canvas, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)

    transformed = []
    for cls_id, xc, yc, bw, bh in boxes:
        px = xc * new_w + left
        py = yc * new_h + top
        pw = bw * new_w
        ph = bh * new_h
        transformed.append((cls_id, px / imgsz, py / imgsz, pw / imgsz, ph / imgsz))
    return canvas, transformed


def size_bucket_coco(area_orig):
    if area_orig <= 32 ** 2:
        return "small"
    if area_orig <= 96 ** 2:
        return "medium"
    return "large"


def size_bucket_resized(area_resized):
    if area_resized <= 16 ** 2:
        return "tiny_16"
    if area_resized <= 32 ** 2:
        return "small_32"
    if area_resized <= 96 ** 2:
        return "medium_96"
    return "large_96"


_ANCHOR_COORDS_CACHE = {}


def _anchor_coordinates(feats):
    """Build (level, row, col) lookup for every flat anchor index (cached by feature map shapes)."""
    key = tuple((int(feat.shape[2]), int(feat.shape[3])) for feat in feats)
    if key not in _ANCHOR_COORDS_CACHE:
        _ANCHOR_COORDS_CACHE[key] = [
            (level, row, col)
            for level, (fh, fw) in enumerate(key)
            for row in range(fh)
            for col in range(fw)
        ]
    return _ANCHOR_COORDS_CACHE[key]


def _box_iou_xyxy(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_loss_and_model(weights, device=None):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.loss import v8DetectionLoss

    if not Path(weights).is_file():
        raise FileNotFoundError("Checkpoint not found; automatic downloads are disabled")
    yolo = YOLO(str(weights))
    model = yolo.model
    target_device = torch.device(
        f"cuda:{device}" if device is not None and str(device).isdigit() else (device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    )
    model = model.to(target_device).float().eval()
    if not hasattr(model, "args") or not hasattr(model.args, "box"):
        from types import SimpleNamespace
        values = model.args if isinstance(getattr(model, "args", None), dict) else {}
        model.args = SimpleNamespace(**{"box": 7.5, "cls": 0.5, "dfl": 1.5, **values})
    loss_fn = v8DetectionLoss(model)
    return yolo, model, loss_fn, target_device


def extract_dense_assignment(model, loss_fn, device, image_bgr, boxes, imgsz=640):
    """Run eval-mode forward + pinned TaskAlignedAssigner on one image and return per-GT anchor sets."""
    import torch
    from ultralytics.utils.tal import make_anchors

    canvas, norm_boxes = letterbox_image_and_boxes(image_bgr, boxes, imgsz=imgsz)
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1).copy()
    tensor = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0

    with torch.no_grad():
        raw_out = model(tensor)
        # 8.3.232 returns a list of raw head maps; newer releases return a dict.
        preds = raw_out[1] if isinstance(raw_out, tuple) else raw_out
        if isinstance(preds, dict):
            feats = preds["feats"]
            distributions, scores = preds["boxes"], preds["scores"]
        else:
            feats = preds
            distributions, scores = torch.cat(
                [feat.view(feat.shape[0], loss_fn.no, -1) for feat in feats], 2
            ).split((loss_fn.reg_max * 4, loss_fn.nc), 1)
        pred_distri = distributions.permute(0, 2, 1).contiguous()
        pred_scores = scores.permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(feats, loss_fn.stride, 0.5)
        pred_bboxes_stride = loss_fn.bbox_decode(anchor_points, pred_distri)
        pred_bboxes_px = (pred_bboxes_stride * stride_tensor)[0]  # (num_anchors, 4) in imgsz coords
        cls_probs = pred_scores.sigmoid()[0]  # (num_anchors, nc)
        coords = _anchor_coordinates(feats)

        if not norm_boxes:
            return {"gt_assignments": [], "num_anchors": len(coords)}

        gt_xyxy = []
        gt_cls = []
        for cls_id, xc, yc, bw, bh in norm_boxes:
            gt_cls.append([float(cls_id)])
            gt_xyxy.append([
                (xc - bw / 2.0) * imgsz,
                (yc - bh / 2.0) * imgsz,
                (xc + bw / 2.0) * imgsz,
                (yc + bh / 2.0) * imgsz,
            ])
        gt_labels = torch.tensor([gt_cls], device=device, dtype=torch.float32)
        gt_bboxes = torch.tensor([gt_xyxy], device=device, dtype=torch.float32)
        mask_gt = torch.ones((1, len(norm_boxes), 1), device=device, dtype=torch.bool)

        _, _, _, fg_mask, target_gt_idx = loss_fn.assigner(
            pred_scores.detach().sigmoid(),
            pred_bboxes_px.unsqueeze(0).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        points = anchor_points * stride_tensor
        inside = ((points[None, :, :] > gt_bboxes[0, :, None, :2] + 1e-9).all(-1)
                  & (points[None, :, :] < gt_bboxes[0, :, None, 2:] - 1e-9).all(-1))
        geometric_counts = inside.sum(1).cpu().tolist()
        contested_counts = (inside & (inside.sum(0) > 1)).sum(1).cpu().tolist()

    fg_indices = torch.nonzero(fg_mask[0].bool(), as_tuple=False).squeeze(1)
    fg_list = fg_indices.cpu().tolist()
    gt_idx_list = target_gt_idx[0, fg_indices].cpu().tolist()
    fg_probs_list = cls_probs[fg_indices].cpu().tolist()
    fg_boxes_list = pred_bboxes_px[fg_indices].cpu().tolist()

    per_gt = [{"positives": {}, "cls_scores": [], "ious": [],
               "geometric_candidates": geometric_counts[index], "contested_candidates": contested_counts[index]}
              for index in range(len(norm_boxes))]
    for anchor_i, g_idx_raw, probs_row, pred_box in zip(fg_list, gt_idx_list, fg_probs_list, fg_boxes_list):
        g_idx = int(g_idx_raw)
        cls_id = int(norm_boxes[g_idx][0])
        coord = coords[int(anchor_i)]
        score = float(probs_row[cls_id])
        iou = float(_box_iou_xyxy(pred_box, gt_xyxy[g_idx]))
        per_gt[g_idx]["positives"][coord] = {"score": score, "iou": iou}
        per_gt[g_idx]["cls_scores"].append(score)
        per_gt[g_idx]["ious"].append(iou)
    return {"gt_assignments": per_gt, "num_anchors": len(coords)}


def summarize_gt_pair(gt_a, gt_b):
    """Compute assignment coverage and churn metrics for a single GT across view A and view B."""
    pos_a = set(gt_a["positives"])
    pos_b = set(gt_b["positives"])
    union = pos_a | pos_b
    inter = pos_a & pos_b
    both_empty = len(union) == 0
    jaccard = (len(inter) / len(union)) if union else None
    churn = (1.0 - jaccard) if jaccard is not None else None
    lost_rate = (len(pos_a - pos_b) / len(pos_a)) if pos_a else None
    gained_rate = (len(pos_b - pos_a) / len(pos_b)) if pos_b else None
    return {
        "pos_a": len(pos_a),
        "pos_b": len(pos_b),
        "both_empty": both_empty,
        "a_empty": len(pos_a) == 0,
        "b_empty": len(pos_b) == 0,
        "jaccard": jaccard,
        "churn": churn,
        "lost_rate": lost_rate,
        "gained_rate": gained_rate,
        "mean_score_a": float(np.mean(gt_a["cls_scores"])) if gt_a["cls_scores"] else None,
        "mean_score_b": float(np.mean(gt_b["cls_scores"])) if gt_b["cls_scores"] else None,
        "mean_iou_a": float(np.mean(gt_a["ious"])) if gt_a["ious"] else None,
        "mean_iou_b": float(np.mean(gt_b["ious"])) if gt_b["ious"] else None,
        "geometric_candidates": gt_a.get("geometric_candidates"),
        "contested_candidates": gt_a.get("contested_candidates"),
    }


def _aggregate_pair_rows(rows):
    if not rows:
        return {"gt_count": 0}
    non_empty = [r for r in rows if not r["both_empty"]]
    a_non_empty = [r for r in rows if r["lost_rate"] is not None]
    scores_a = [r["mean_score_a"] for r in rows if r["mean_score_a"] is not None]
    scores_b = [r["mean_score_b"] for r in rows if r["mean_score_b"] is not None]
    ious_a = [r["mean_iou_a"] for r in rows if r["mean_iou_a"] is not None]
    ious_b = [r["mean_iou_b"] for r in rows if r["mean_iou_b"] is not None]
    return {
        "gt_count": len(rows),
        "both_empty_count": sum(r["both_empty"] for r in rows),
        "both_empty_rate": sum(r["both_empty"] for r in rows) / len(rows),
        "a_unassigned_rate": sum(r["a_empty"] for r in rows) / len(rows),
        "b_unassigned_rate": sum(r["b_empty"] for r in rows) / len(rows),
        "mean_pos_a": float(np.mean([r["pos_a"] for r in rows])),
        "mean_pos_b": float(np.mean([r["pos_b"] for r in rows])),
        "mean_jaccard": float(np.mean([r["jaccard"] for r in non_empty])) if non_empty else None,
        "mean_churn": float(np.mean([r["churn"] for r in non_empty])) if non_empty else None,
        "mean_lost_rate": float(np.mean([r["lost_rate"] for r in a_non_empty])) if a_non_empty else None,
        "mean_cls_score_a": float(np.mean(scores_a)) if scores_a else None,
        "mean_cls_score_b": float(np.mean(scores_b)) if scores_b else None,
        "mean_iou_a": float(np.mean(ious_a)) if ious_a else None,
        "mean_iou_b": float(np.mean(ious_b)) if ious_b else None,
    }


def run_ab_assignment_diagnostic(
    dataset,
    weights,
    output_dir,
    presets=("identity", "blur_mild", "blur_moderate", "contrast_moderate", "color_cast_moderate", "combined_mild"),
    imgsz=640,
    max_images=None,
    seed=0,
    device=None,
):
    """Measure dense TaskAlignedAssigner stability between raw view A and degraded view B."""
    output_dir = Path(output_dir)
    if imgsz <= 0 or imgsz % 32:
        raise ValueError("imgsz must be positive and divisible by 32")
    if max_images is not None and max_images <= 0:
        raise ValueError("max_images must be positive")
    if not presets or any(preset not in DEGRADATION_PRESETS for preset in presets):
        raise ValueError("Select at least one valid degradation preset")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [r for r in dataset.records if r["boxes"]]
    if max_images is not None and max_images < len(records):
        rng = random.Random(seed)
        records = rng.sample(records, max_images)

    _, model, loss_fn, target_device = load_loss_and_model(weights, device=device)
    if model is not None and [model.names[i] for i in range(len(model.names))] != dataset.names:
        raise ValueError("Checkpoint class names/order differ from data YAML")

    all_rows = []
    rows_by_preset = {preset: [] for preset in presets}
    for record in records:
        img_a = cv2.imread(str(record["path"]))
        if img_a is None:
            raise ValueError(f"Unreadable image: {record['path']}")
        res_a = extract_dense_assignment(model, loss_fn, target_device, img_a, record["boxes"], imgsz=imgsz)
        scale = min(imgsz / record["height"], imgsz / record["width"])

        for preset in presets:
            img_b = apply_degradation(img_a, preset)
            res_b = extract_dense_assignment(model, loss_fn, target_device, img_b, record["boxes"], imgsz=imgsz)
            if preset == "identity" and res_a != res_b:
                raise RuntimeError("Independent A=B forwards produced different assignments or scores")
            for g_idx, ((cls_id, _, _, bw, bh), gt_a, gt_b) in enumerate(
                zip(record["boxes"], res_a["gt_assignments"], res_b["gt_assignments"])
            ):
                area_orig = (bw * record["width"]) * (bh * record["height"])
                area_res = area_orig * (scale ** 2)
                pair_stats = summarize_gt_pair(gt_a, gt_b)
                row = {
                    "preset": preset,
                    "image_id": record["id"],
                    "file_name": record["file_name"],
                    "gt_index": g_idx,
                    "class_id": cls_id,
                    "class_name": dataset.names[cls_id],
                    "orig_area": round(area_orig, 2),
                    "resized_area": round(area_res, 2),
                    "coco_size": size_bucket_coco(area_orig),
                    "resized_size": size_bucket_resized(area_res),
                    **pair_stats,
                }
                rows_by_preset[preset].append(row)
                all_rows.append(row)

    summary_by_preset = {}
    for preset in presets:
        preset_rows = rows_by_preset[preset]
        by_coco = defaultdict(list)
        by_resized = defaultdict(list)
        for row in preset_rows:
            by_coco[row["coco_size"]].append(row)
            by_resized[row["resized_size"]].append(row)
        summary_by_preset[preset] = {
            "overall": _aggregate_pair_rows(preset_rows),
            "by_coco_size": {k: _aggregate_pair_rows(by_coco[k]) for k in ("small", "medium", "large") if by_coco[k]},
            "by_resized_size": {
                k: _aggregate_pair_rows(by_resized[k])
                for k in ("tiny_16", "small_32", "medium_96", "large_96")
                if by_resized[k]
            },
            "by_class": {name: _aggregate_pair_rows([r for r in preset_rows if r["class_name"] == name])
                         for name in dataset.names},
        }

    csv_path = output_dir / "ab_gt_assignments.csv"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    report = {
        "weights": str(weights),
        "split": dataset.split,
        "images_evaluated": len(records),
        "imgsz": imgsz,
        "seed": seed,
        "dataset_fingerprint": dataset.fingerprint(),
        "model_mode": "eval; frozen BatchNorm; no gradients; FP32",
        "identity_control": "independent forward; exact assignment and score comparison",
        "presets": summary_by_preset,
    }
    if Path(weights).is_file():
        from pipeline.spectral_diagnostics import provenance
        report.update(provenance(weights))
    write_json(output_dir / "ab_assignment_summary.json", report)
    return report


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
