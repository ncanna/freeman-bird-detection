"""
Create a train/val/test split in which every site (and therefore every video and frame) lives
in exactly one split.

    python utilities/create_split.py data/annotations/master_coco.json \
        --train 0.7 --val 0.2 --test 0.1 --out data/splits/master_split.json

Output is the split.json format used by the framework: {"train": [video stems], "val": [...], "test": [...]}.
Percentages may be given as fractions (0.7) or percents (70); they must sum to 1 / 100.
With only a handful of sites the achieved frame fractions are approximate; the achieved
values are printed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_dataset_prep_tools import compute_split_statistics, site_video_split, split_report


def _normalize(train, val, test):
    vals = [train, val, test]
    if max(vals) > 1.0:  # given as percents
        vals = [v / 100.0 for v in vals]
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coco_json", help="COCO annotation file (frame names like H23_IMG_0050_frame_000000.png)")
    ap.add_argument("--train", type=float, default=0.70, help="train share (default 0.70)")
    ap.add_argument("--val", type=float, default=0.20, help="val share (default 0.20)")
    ap.add_argument("--test", type=float, default=0.10, help="test share (default 0.10)")
    ap.add_argument("--out", default=None, help="output split JSON (default: <coco stem>_split.json beside the COCO file's ../splits)")
    ap.add_argument("--density-weight", type=float, default=0.0,
                    help="weight on balancing %% annotated across splits vs. hitting the target sizes (default 0 = ignore density)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--category", default="bird", help="bird category name (default 'bird')")
    args = ap.parse_args()

    train_f, val_f, test_f = _normalize(args.train, args.val, args.test)
    if abs(train_f + val_f + test_f - 1.0) > 1e-6:
        ap.error(f"train+val+test must sum to 1 (or 100), got {train_f + val_f + test_f:.4f}")

    out = Path(args.out) if args.out else Path("data/splits") / f"{Path(args.coco_json).stem}_split.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    df = compute_split_statistics(args.coco_json, bird_category_name=args.category)
    train, val, test = site_video_split(df, train_f, val_f, test_f, random_state=args.seed,
                                  density_weight=args.density_weight)
    out.write_text(json.dumps({"train": sorted(train), "val": sorted(val), "test": sorted(test)}, indent=2))
    print(f"Split saved to {out}")

    split_report(
        df,
        {"Train": train, "Val": val, "Test": test},
        targets={"Train": train_f, "Val": val_f, "Test": test_f},
    )


if __name__ == "__main__":
    main()
