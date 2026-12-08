from pathlib import Path
import argparse, json, csv
import numpy as np

def read_image(path: Path):
    suffixes = "".join(path.suffixes).lower()

    if suffixes.endswith(".nii.gz") or suffixes.endswith(".nii"):
        try:
            import SimpleITK as sitk
            return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        except Exception:
            import nibabel as nib
            return np.asarray(nib.load(str(path)).get_fdata())

    from PIL import Image
    arr = np.asarray(Image.open(path))

    if arr.ndim == 3:
        # labels/predictions should normally be single-channel.
        # If a palette/RGB image appears, take first channel if possible.
        arr = arr[..., 0]

    return arr.astype(np.int64)

def strip_nii_gz_name(p: Path):
    name = p.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return p.stem

def dice_score(pred, gt, cls):
    pred_bin = pred == cls
    gt_bin = gt == cls

    denom = pred_bin.sum() + gt_bin.sum()
    if denom == 0:
        return np.nan

    return float(2.0 * np.logical_and(pred_bin, gt_bin).sum() / denom)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    gt_dir = Path(args.gt)
    pred_dir = Path(args.pred)

    pred_files = []
    for ext in ["*.png", "*.nii.gz", "*.nii", "*.tif", "*.tiff"]:
        pred_files.extend(pred_dir.glob(ext))
    pred_files = sorted(pred_files)

    if not pred_files:
        raise SystemExit(f"No prediction files found in {pred_dir}")

    rows = []

    for pred_file in pred_files:
        case_id = strip_nii_gz_name(pred_file)

        gt_file = None
        for ext in [".png", ".nii.gz", ".nii", ".tif", ".tiff"]:
            candidate = gt_dir / f"{case_id}{ext}"
            if candidate.exists():
                gt_file = candidate
                break

        if gt_file is None:
            print(f"WARNING: no GT found for {case_id}, skipping")
            continue

        pred = read_image(pred_file)
        gt = read_image(gt_file)

        if pred.shape != gt.shape:
            raise RuntimeError(f"Shape mismatch for {case_id}: pred={pred.shape}, gt={gt.shape}")

        anus = dice_score(pred, gt, 1)
        rectum = dice_score(pred, gt, 2)
        uterus = dice_score(pred, gt, 3)
        mean_fg = float(np.nanmean([anus, rectum, uterus]))

        rows.append({
            "case_id": case_id,
            "mean_fg_dice": mean_fg,
            "anus_dice": anus,
            "rectum_dice": rectum,
            "uterus_dice": uterus,
        })

    if not rows:
        raise SystemExit("No cases evaluated")

    def mean_metric(key):
        vals = np.array([r[key] for r in rows], dtype=float)
        return float(np.nanmean(vals))

    summary = {
        "num_cases": len(rows),
        "mean_fg_dice": mean_metric("mean_fg_dice"),
        "anus_dice": mean_metric("anus_dice"),
        "rectum_dice": mean_metric("rectum_dice"),
        "uterus_dice": mean_metric("uterus_dice"),
    }

    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "mean_fg_dice", "anus_dice", "rectum_dice", "uterus_dice"])
        writer.writeheader()
        writer.writerows(rows)

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=4)

    print(json.dumps(summary, indent=4))

if __name__ == "__main__":
    main()
