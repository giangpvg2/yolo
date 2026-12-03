"""CLI for Gate D3 diagnostics: H-A (A/B assignment stability) and H-F (new FP inspection)."""

import argparse
import json
from pathlib import Path

from pipeline.data import load_dataset
from pipeline.diagnostics import (
    DEGRADATION_PRESETS,
    extract_new_fp_samples,
    run_ab_assignment_diagnostic,
)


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
        preds_b0 = json.loads(args.preds_b0.read_text(encoding="utf-8"))
        preds_b1 = json.loads(args.preds_b1.read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    main()
