import argparse
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter, zoom

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss


CLASS_IDS = [1, 2, 3]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_rgb(path: Path, size_hw: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32)
    return arr


def load_label(path: Path, size_hw: tuple[int, int]) -> np.ndarray:
    lab = Image.open(path)
    lab = lab.resize((size_hw[1], size_hw[0]), Image.NEAREST)
    arr = np.asarray(lab)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.int64)
    arr[arr < 0] = 0
    return arr


def zscore_per_channel(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    for c in range(img.shape[-1]):
        x = img[..., c]
        mean = x.mean()
        std = x.std()
        if std < 1e-8:
            std = 1.0
        img[..., c] = (x - mean) / std
    return img


def apply_spatial_transform(img: np.ndarray, lab: np.ndarray, rng: np.random.Generator):
    h, w = lab.shape

    do_rot = rng.random() < 0.2
    do_scale = rng.random() < 0.2

    angle = rng.uniform(-np.pi, np.pi) if do_rot else 0.0
    scale = rng.uniform(0.7, 1.4) if do_scale else 1.0

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    matrix = np.array(
        [
            [cos_a / scale, sin_a / scale],
            [-sin_a / scale, cos_a / scale],
        ],
        dtype=np.float32,
    )

    center = np.array([h / 2.0, w / 2.0], dtype=np.float32)
    offset = center - matrix @ center

    out_img = np.zeros_like(img, dtype=np.float32)

    for c in range(img.shape[-1]):
        out_img[..., c] = affine_transform(
            img[..., c],
            matrix,
            offset=offset,
            output_shape=(h, w),
            order=1,
            mode="constant",
            cval=0.0,
        )

    out_lab = affine_transform(
        lab,
        matrix,
        offset=offset,
        output_shape=(h, w),
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.int64)

    return out_img, out_lab


def apply_mirroring(img: np.ndarray, lab: np.ndarray, rng: np.random.Generator):
    if rng.random() < 0.5:
        img = np.flip(img, axis=0).copy()
        lab = np.flip(lab, axis=0).copy()

    if rng.random() < 0.5:
        img = np.flip(img, axis=1).copy()
        lab = np.flip(lab, axis=1).copy()

    return img, lab


def apply_gaussian_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.1:
        var = rng.uniform(0.0, 0.1)
        noise = rng.normal(0.0, np.sqrt(var), size=img.shape[:2]).astype(np.float32)
        img = img + noise[..., None]
    return img


def apply_gaussian_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.2:
        for c in range(img.shape[-1]):
            if rng.random() < 0.5:
                sigma = rng.uniform(0.5, 1.0)
                img[..., c] = gaussian_filter(img[..., c], sigma=sigma)
    return img


def apply_brightness(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.15:
        for c in range(img.shape[-1]):
            multiplier = rng.uniform(0.75, 1.25)
            img[..., c] = img[..., c] * multiplier
    return img


def apply_contrast(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.15:
        for c in range(img.shape[-1]):
            x = img[..., c]
            old_min, old_max = x.min(), x.max()
            mean = x.mean()
            factor = rng.uniform(0.75, 1.25)
            x = (x - mean) * factor + mean
            x = np.clip(x, old_min, old_max)
            img[..., c] = x
    return img


def apply_simulate_lowres(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.25:
        h, w, ch = img.shape
        scale = rng.uniform(0.5, 1.0)

        for c in range(ch):
            if rng.random() < 0.5:
                x = img[..., c]
                small = zoom(x, zoom=scale, order=1)

                if small.shape[0] < 1 or small.shape[1] < 1:
                    continue

                back = zoom(
                    small,
                    zoom=(h / small.shape[0], w / small.shape[1]),
                    order=1,
                )

                if back.shape[0] < h or back.shape[1] < w:
                    padded = np.zeros((h, w), dtype=back.dtype)
                    padded[: back.shape[0], : back.shape[1]] = back
                    back = padded

                img[..., c] = back[:h, :w]
    return img


def gamma_channel(x: np.ndarray, gamma: float, invert: bool = False, retain_stats: bool = True) -> np.ndarray:
    old_mean = x.mean()
    old_std = x.std()

    xmin = x.min()
    xmax = x.max()

    if xmax - xmin < 1e-8:
        return x

    y = (x - xmin) / (xmax - xmin)

    if invert:
        y = 1.0 - y

    y = np.power(np.clip(y, 0.0, 1.0), gamma)

    if invert:
        y = 1.0 - y

    y = y * (xmax - xmin) + xmin

    if retain_stats:
        new_mean = y.mean()
        new_std = y.std()
        if new_std > 1e-8:
            y = (y - new_mean) / new_std * old_std + old_mean

    return y.astype(np.float32)


def apply_gamma(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.1:
        for c in range(img.shape[-1]):
            gamma = rng.uniform(0.7, 1.5)
            img[..., c] = gamma_channel(img[..., c], gamma, invert=True, retain_stats=True)

    if rng.random() < 0.3:
        for c in range(img.shape[-1]):
            gamma = rng.uniform(0.7, 1.5)
            img[..., c] = gamma_channel(img[..., c], gamma, invert=False, retain_stats=True)

    return img


def nnunet_style_augment(img: np.ndarray, lab: np.ndarray, rng: np.random.Generator):
    img, lab = apply_spatial_transform(img, lab, rng)

    img = apply_gaussian_noise(img, rng)
    img = apply_gaussian_blur(img, rng)
    img = apply_brightness(img, rng)
    img = apply_contrast(img, rng)
    img = apply_simulate_lowres(img, rng)
    img = apply_gamma(img, rng)

    img, lab = apply_mirroring(img, lab, rng)

    lab[lab < 0] = 0
    return img, lab


class PFUSDataset(Dataset):
    def __init__(self, data_root, cases, image_size, train, seed):
        self.data_root = Path(data_root)
        self.cases = cases
        self.image_size = tuple(image_size)
        self.train = train
        self.seed = seed

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        image_path, label_path = self.cases[idx]

        img = load_rgb(image_path, self.image_size)
        lab = load_label(label_path, self.image_size)

        img = zscore_per_channel(img)

        if self.train:
            entropy = int(time.time() * 1_000_000) % 1_000_000_000
            worker_seed = self.seed + idx * 1009 + entropy
            rng = np.random.default_rng(worker_seed)
            img, lab = nnunet_style_augment(img, lab, rng)

        img = np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32)
        lab = np.ascontiguousarray(lab[None]).astype(np.int64)

        return torch.from_numpy(img), torch.from_numpy(lab)


def collect_cases(data_root):
    data_root = Path(data_root)
    image_dir = data_root / "imagesTr"
    label_dir = data_root / "labelsTr"

    image_paths = sorted(image_dir.glob("*_0000.png"))
    cases = []

    for img_path in image_paths:
        label_name = img_path.name.replace("_0000.png", ".png")
        label_path = label_dir / label_name

        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label: {label_path}")

        cases.append((img_path, label_path))

    if len(cases) == 0:
        raise RuntimeError(f"No training cases found in {image_dir}")

    return cases


def split_cases(cases, fold, n_folds):
    train_cases = []
    val_cases = []

    for i, case in enumerate(cases):
        if i % n_folds == fold:
            val_cases.append(case)
        else:
            train_cases.append(case)

    return train_cases, val_cases


def compute_dice(pred, gt, cls):
    p = pred == cls
    g = gt == cls
    denom = p.sum() + g.sum()

    if denom == 0:
        return None

    return (2.0 * (p & g).sum() / denom).item()


@torch.no_grad()
def validate(model, loader, device, max_batches=None):
    model.eval()

    fg_scores = []
    class_scores = {1: [], 2: [], 3: []}

    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        gt = y[:, 0]

        for bi in range(pred.shape[0]):
            case_scores = []

            for cls in CLASS_IDS:
                d = compute_dice(pred[bi], gt[bi], cls)

                if d is not None:
                    class_scores[cls].append(float(d))
                    case_scores.append(float(d))

            if case_scores:
                fg_scores.append(float(np.mean(case_scores)))

    result = {
        "mean_fg_dice": float(np.mean(fg_scores)) if fg_scores else 0.0,
        "anus_dice": float(np.mean(class_scores[1])) if class_scores[1] else 0.0,
        "rectum_dice": float(np.mean(class_scores[2])) if class_scores[2] else 0.0,
        "uterus_dice": float(np.mean(class_scores[3])) if class_scores[3] else 0.0,
    }

    return result


def build_model(image_size, feature_size):
    try:
        return SwinUNETR(
            img_size=image_size,
            in_channels=3,
            out_channels=4,
            feature_size=feature_size,
            spatial_dims=2,
            use_checkpoint=True,
        )
    except TypeError:
        return SwinUNETR(
            in_channels=3,
            out_channels=4,
            feature_size=feature_size,
            spatial_dims=2,
            use_checkpoint=True,
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--n_folds", type=int, default=5)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min_epochs", type=int, default=50)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps_per_epoch", type=int, default=250)
    parser.add_argument("--val_batches", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--image_height", type=int, default=512)
    parser.add_argument("--image_width", type=int, default=768)
    parser.add_argument("--feature_size", type=int, default=24)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    seed_everything(args.seed + args.fold)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size = (args.image_height, args.image_width)

    all_cases = collect_cases(args.data_root)
    train_cases, val_cases = split_cases(all_cases, args.fold, args.n_folds)

    print(f"Data root: {args.data_root}")
    print(f"Output dir: {output_dir}")
    print(f"Fold: {args.fold}/{args.n_folds}")
    print(f"Train cases: {len(train_cases)}")
    print(f"Val cases: {len(val_cases)}")
    print(f"Image size: {image_size}")
    print("Augmentation: nnU-Net-style")
    print("Rotation p=0.2 range=-180..180")
    print("Scaling p=0.2 range=0.7..1.4")
    print("Mirroring axes=(0,1)")
    print("Noise p=0.1 variance=0..0.1")
    print("Blur p=0.2 sigma=0.5..1.0")
    print("Brightness p=0.15 multiplier=0.75..1.25")
    print("Contrast p=0.15 range=0.75..1.25")
    print("Simulated low resolution p=0.25 scale=0.5..1.0")
    print("Gamma inverted p=0.1 range=0.7..1.5")
    print("Gamma non-inverted p=0.3 range=0.7..1.5")
    print("Elastic deformation disabled")

    train_ds = PFUSDataset(
        args.data_root,
        train_cases,
        image_size=image_size,
        train=True,
        seed=args.seed + args.fold * 10000,
    )

    val_ds = PFUSDataset(
        args.data_root,
        val_cases,
        image_size=image_size,
        train=False,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model(image_size, args.feature_size).to(device)

    loss_fn = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        include_background=True,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_dice = -1.0
    best_epoch = -1
    epochs_without_improvement = 0

    history_path = output_dir / "history.csv"

    with open(history_path, "w") as f:
        f.write("epoch,train_loss,val_mean_fg_dice,val_anus_dice,val_rectum_dice,val_uterus_dice\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []

        train_iter = iter(train_loader)

        for step in range(args.steps_per_epoch):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))

        val = validate(model, val_loader, device, max_batches=args.val_batches)
        train_loss = float(np.mean(epoch_losses))

        print(
            f"Epoch {epoch:03d} | "
            f"loss={train_loss:.6f} | "
            f"val_fg={val['mean_fg_dice']:.6f} | "
            f"anus={val['anus_dice']:.6f} | "
            f"rectum={val['rectum_dice']:.6f} | "
            f"uterus={val['uterus_dice']:.6f}",
            flush=True,
        )

        with open(history_path, "a") as f:
            f.write(
                f"{epoch},{train_loss:.8f},{val['mean_fg_dice']:.8f},"
                f"{val['anus_dice']:.8f},{val['rectum_dice']:.8f},{val['uterus_dice']:.8f}\n"
            )

        if val["mean_fg_dice"] > best_dice:
            best_dice = val["mean_fg_dice"]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_dice": best_dice,
                    "args": vars(args),
                },
                output_dir / "checkpoint_best.pth",
            )

            print(f"Saved new best checkpoint: epoch={epoch}, dice={best_dice:.6f}", flush=True)

        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_dice": best_dice,
                "args": vars(args),
            },
            output_dir / "checkpoint_final.pth",
        )

        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best dice: {best_dice:.6f}")
            break

    print(f"Training finished. Best epoch: {best_epoch}, best dice: {best_dice:.6f}")


if __name__ == "__main__":
    main()
