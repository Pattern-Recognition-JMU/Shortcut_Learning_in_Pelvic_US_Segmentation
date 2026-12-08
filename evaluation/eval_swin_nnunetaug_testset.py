import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from train_swin_pfus_nnunet_aug import load_rgb, load_label, zscore_per_channel, build_model


CLASSES = {
    1: "anus",
    2: "rectum",
    3: "uterus",
}


def dice_np(pred, gt, cls):
    p = pred == cls
    g = gt == cls
    denom = int(p.sum() + g.sum())
    if denom == 0:
        return None
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / denom


def collect_cases(data_root):
    data_root = Path(data_root)
    image_dir = data_root / "imagesTs"
    label_dir = data_root / "labelsTs"

    image_paths = sorted(image_dir.glob("*_0000.png"))
    cases = []

    for img_path in image_paths:
        label_path = label_dir / img_path.name.replace("_0000.png", ".png")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label: {label_path}")
        cases.append((img_path, label_path))

    if len(cases) == 0:
        raise RuntimeError(f"No test images found in {image_dir}")

    return cases


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--testset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--image_height", type=int, default=512)
    parser.add_argument("--image_width", type=int, default=768)
    parser.add_argument("--feature_size", type=int, default=24)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size = (args.image_height, args.image_width)

    print(f"Testset: {args.testset}")
    print(f"Fold: {args.fold}")
    print(f"Data root: {args.data_root}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output dir: {output_dir}")
    print(f"Image size: {image_size}")

    cases = collect_cases(args.data_root)
    print(f"Cases: {len(cases)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model(image_size, args.feature_size).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    rows = []
    fg_scores = []
    class_scores = {1: [], 2: [], 3: []}

    for idx, (img_path, label_path) in enumerate(cases, start=1):
        img = load_rgb(img_path, image_size)
        lab = load_label(label_path, image_size)
        img = zscore_per_channel(img)

        x = np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32)
        x = torch.from_numpy(x[None]).to(device)

        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int16)

        case_dices = {}
        valid = []

        for cls, name in CLASSES.items():
            d = dice_np(pred, lab, cls)
            case_dices[f"{name}_dice"] = d
            if d is not None:
                class_scores[cls].append(d)
                valid.append(d)

        mean_fg = float(np.mean(valid)) if valid else None
        if mean_fg is not None:
            fg_scores.append(mean_fg)

        row = {
            "case": img_path.name.replace("_0000.png", ""),
            "mean_fg_dice": mean_fg,
            **case_dices,
        }
        rows.append(row)

        if idx % 250 == 0:
            print(f"Processed {idx}/{len(cases)}", flush=True)

    metrics = {
        "testset": args.testset,
        "fold": args.fold,
        "n_cases": len(cases),
        "mean_fg_dice": float(np.mean(fg_scores)),
        "anus_dice": float(np.mean(class_scores[1])),
        "rectum_dice": float(np.mean(class_scores[2])),
        "uterus_dice": float(np.mean(class_scores[3])),
    }

    csv_path = output_dir / "case_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:")
    print(csv_path)
    print(json_path)
    print("Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
