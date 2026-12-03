"""CLI for Gate D3 diagnostics: H-A (A/B assignment stability) and H-F (new FP inspection)."""

import argparse
import json
from pathlib import Path

from pipeline.data import load_dataset
from pipeline.diagnostics import (
    DEGRADATION_PRESETS,
    extract_new_fp_samples,
    load_diagnostic_predictions,
    run_ab_assignment_diagnostic,
)
from pipeline.spectral_diagnostics import run_spectral_probe, run_spectral_intervention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ab_parser = subparsers.add_parser("ab-assignment", help="Measure TaskAlignedAssigner stability on A/B pairs")
    ab_parser.add_argument("--data", default="configs/data_dev.yaml")
    ab_parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    ab_parser.add_argument("--weights", type=Path, required=True)
    ab_parser.add_argument("--output", type=Path, default=Path("reports/diagnostics/ab-assignment"))
    ab_parser.add_argument("--presets", nargs="+", choices=list(DEGRADATION_PRESETS),
                           default=["identity", "blur_mild", "blur_moderate",
                                    "contrast_moderate", "color_cast_moderate", "combined_mild"])
    ab_parser.add_argument("--imgsz", type=int, default=640)
    ab_parser.add_argument("--max-images", type=int, default=400)
    ab_parser.add_argument("--seed", type=int, default=0)
    ab_parser.add_argument("--device", default=None)

    fp_parser = subparsers.add_parser("new-fp", help="Extract and visualize new FPs introduced by B1 over B0")
    fp_parser.add_argument("--data", default="configs/data_dev.yaml")
    fp_parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    fp_parser.add_argument("--preds-b0", type=Path, required=True)
    fp_parser.add_argument("--preds-b1", type=Path, required=True)
    fp_parser.add_argument("--groups", type=Path)
    fp_parser.add_argument("--output", type=Path, default=Path("reports/diagnostics/fp_review"))
    fp_parser.add_argument("--confidence", type=float, default=0.25)
    fp_parser.add_argument("--match-iou", type=float, default=0.5)
    fp_parser.add_argument("--sample-count", type=int, default=50)
    fp_parser.add_argument("--seed", type=int, default=0)

    spectral = subparsers.add_parser("spectral-probe", help="Test whether Haar P2 adds TP/FP information beyond P3")
    spectral.add_argument("--data", default="configs/data_dev.yaml")
    spectral.add_argument("--split", choices=["train", "val"], default="val")
    spectral.add_argument("--weights", type=Path, required=True)
    spectral.add_argument("--predictions", type=Path, required=True)
    spectral.add_argument("--groups", type=Path)
    spectral.add_argument("--scene-groups", type=Path, help="JSON mapping dataset file_name to scene ID")
    spectral.add_argument("--output", type=Path, default=Path("reports/diagnostics/spectral-probe"))
    spectral.add_argument("--confidence", type=float, default=0.25)
    spectral.add_argument("--match-iou", type=float, default=0.5)
    spectral.add_argument("--imgsz", type=int, default=640)
    spectral.add_argument("--max-images", type=int, default=400)
    spectral.add_argument("--holdout-fraction", type=float, default=0.3)
    spectral.add_argument("--seed", type=int, default=0)
    spectral.add_argument("--device", default=None)

    intervention = subparsers.add_parser("spectral-intervention", help="Attenuate one P2 Haar band with identity control")
    intervention.add_argument("--data", default="configs/data_dev.yaml")
    intervention.add_argument("--split", choices=["train", "val"], default="val")
    intervention.add_argument("--weights", type=Path, required=True)
    intervention.add_argument("--groups", type=Path)
    intervention.add_argument("--output", type=Path, default=Path("reports/diagnostics/spectral-intervention"))
    intervention.add_argument("--band", choices=["LL", "LH", "HL", "HH"], default="HH")
    intervention.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    intervention.add_argument("--imgsz", type=int, default=640)
    intervention.add_argument("--max-images", type=int, default=100)
    intervention.add_argument("--seed", type=int, default=0)
    intervention.add_argument("--device", default=None)

    args = parser.parse_args()
    dataset = load_dataset(args.data, args.split)

    if args.command == "ab-assignment":
        if not args.weights.is_file():
            parser.error(f"Checkpoint not found: {args.weights}")
        report = run_ab_assignment_diagnostic(
            dataset=dataset,
            weights=args.weights,
            output_dir=args.output,
            presets=args.presets,
            imgsz=args.imgsz,
            max_images=args.max_images,
            seed=args.seed,
            device=args.device,
        )
        print(json.dumps(report["presets"], indent=2))
    elif args.command == "new-fp":
        preds_b0 = load_diagnostic_predictions(args.preds_b0, dataset)
        preds_b1 = load_diagnostic_predictions(args.preds_b1, dataset)
        groups = json.loads(args.groups.read_text(encoding="utf-8")) if args.groups else None
        summary = extract_new_fp_samples(
            dataset=dataset,
            preds_b0=preds_b0,
            preds_b1=preds_b1,
            output_dir=args.output,
            groups=groups,
            confidence=args.confidence,
            match_iou=args.match_iou,
            sample_count=args.sample_count,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "spectral-probe":
        report = run_spectral_probe(
            dataset, args.weights, load_diagnostic_predictions(args.predictions, dataset, args.imgsz), args.output,
            groups=json.loads(args.groups.read_text(encoding="utf-8")) if args.groups else None,
            scene_groups=json.loads(args.scene_groups.read_text(encoding="utf-8")) if args.scene_groups else None,
            confidence=args.confidence, match_iou=args.match_iou, imgsz=args.imgsz,
            max_images=args.max_images, seed=args.seed, device=args.device, holdout_fraction=args.holdout_fraction,
        )
        print(json.dumps({key: report[key] for key in ("probes", "spectral_delta_auc_over_p3", "spectral_delta_auc_ci95")}, indent=2))
    elif args.command == "spectral-intervention":
        report = run_spectral_intervention(
            dataset, args.weights, args.output,
            groups=json.loads(args.groups.read_text(encoding="utf-8")) if args.groups else None,
            imgsz=args.imgsz, max_images=args.max_images, seed=args.seed, device=args.device,
            scales=args.scales, band=args.band,
        )
        print(json.dumps({"images": report["images"], "conditions": list(report["conditions"])}, indent=2))


if __name__ == "__main__":
    main()
