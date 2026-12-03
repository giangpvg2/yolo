"""Review false positives introduced by a candidate detector over a baseline."""

import argparse
import json
from pathlib import Path

from pipeline.data import load_dataset
from pipeline.diagnostics import extract_new_fp_samples, load_diagnostic_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fp_parser = subparsers.add_parser("new-fp", help="Render candidate FPs absent from baseline FPs")
    fp_parser.add_argument("--data", default="configs/data_dev.yaml")
    fp_parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    fp_parser.add_argument("--preds-b0", type=Path, required=True, help="Baseline COCO predictions")
    fp_parser.add_argument("--preds-b1", type=Path, required=True, help="Candidate COCO predictions")
    fp_parser.add_argument("--groups", type=Path)
    fp_parser.add_argument("--output", type=Path, default=Path("reports/fp_review"))
    fp_parser.add_argument("--confidence", type=float, default=0.25)
    fp_parser.add_argument("--match-iou", type=float, default=0.5)
    fp_parser.add_argument("--sample-count", type=int, default=50)
    fp_parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    dataset = load_dataset(args.data, args.split)
    summary = extract_new_fp_samples(
        dataset=dataset,
        preds_b0=load_diagnostic_predictions(args.preds_b0, dataset),
        preds_b1=load_diagnostic_predictions(args.preds_b1, dataset),
        output_dir=args.output,
        groups=json.loads(args.groups.read_text(encoding="utf-8")) if args.groups else None,
        confidence=args.confidence,
        match_iou=args.match_iou,
        sample_count=args.sample_count,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
