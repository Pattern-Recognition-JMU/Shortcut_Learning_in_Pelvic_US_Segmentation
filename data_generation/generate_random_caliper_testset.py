from pathlib import Path
import os
import hashlib
import json
import random
import shutil

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


NNUNET_RAW = Path(os.environ["nnUNet_raw"]).expanduser()
SOURCE_CLEAN_ROOT = NNUNET_RAW / "Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
OLD_RANDOM_ROOT = NNUNET_RAW / "Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_FIXED_MPL"
OUTPUT_ROOT = NNUNET_RAW / "Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_EXACTSTYLE"
REFERENCE_PLAN_PATH = (
    Path(__file__).resolve().parent
    / "metadata"
    / "Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_EXACTSTYLE_random_caliper_plan.json"
)

IMAGES_TS = SOURCE_CLEAN_ROOT / "imagesTs"
LABELS_TS = SOURCE_CLEAN_ROOT / "labelsTs"
OUT_IMAGES = OUTPUT_ROOT / "imagesTs"
OUT_LABELS = OUTPUT_ROOT / "labelsTs"

SEED = 20260806
TARGET_CLASS = 3
UTERUS_MIN_PIXELS = 20

MIN_LINE_FRAC = 0.15

RANDOM_MARGIN_FRAC = 0.08
RANDOM_MARGIN_MIN_PX = 12

MAX_RETRIES = 50
DPI = 100

PLACEMENT_PROBS = {
    "on_uterus": 0.34,
    "partial_on_uterus": 0.33,
    "random_anywhere": 0.33,
}


def stable_rng(case_id):
    key = f"{SEED}:{case_id}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return random.Random(value)


def find_label_for_image(img_path):
    direct = LABELS_TS / img_path.name.replace("_0000.png", ".png")

    if direct.exists():
        return direct

    case = img_path.name.replace("_0000.png", "").replace(".png", "")
    matches = sorted(LABELS_TS.glob(f"{case}*.png"))

    if matches:
        return matches[0]

    raise FileNotFoundError(f"No label found for {img_path.name}")


def case_id_from_image(path):
    return path.name.replace("_0000.png", "").replace(".png", "")


def load_old_mode_plan():
    plan_path = OLD_RANDOM_ROOT / "random_caliper_plan.json"

    if not plan_path.exists():
        return {}, None

    with open(plan_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data.get("cases", data if isinstance(data, list) else [])

    mapping = {}

    for row in rows:
        if not isinstance(row, dict):
            continue

        raw = row.get("case") or row.get("case_id")
        mode = row.get("mode")

        if not raw or mode not in PLACEMENT_PROBS:
            continue

        cid = Path(str(raw)).name.replace("_0000.png", "").replace(".png", "")
        mapping[cid] = mode

    return mapping, plan_path


def load_reference_plan():
    """Load the exact case-wise placements used in the reported experiment."""
    if not REFERENCE_PLAN_PATH.is_file():
        return {}

    with open(REFERENCE_PLAN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data.get("cases", [])
    return {
        row["case_id"]: row
        for row in rows
        if isinstance(row, dict) and row.get("case_id")
    }


def choose_mode(rng):
    r = rng.random()
    acc = 0.0

    for mode, prob in PLACEMENT_PROBS.items():
        acc += prob

        if r <= acc:
            return mode

    return "random_anywhere"


def margin_xy(w, h):
    mx = max(
        RANDOM_MARGIN_MIN_PX,
        int(round(w * RANDOM_MARGIN_FRAC))
    )

    my = max(
        RANDOM_MARGIN_MIN_PX,
        int(round(h * RANDOM_MARGIN_FRAC))
    )

    mx = min(mx, max(0, (w - 2) // 2))
    my = min(my, max(0, (h - 2) // 2))

    return mx, my


def choose_random_image_point(rng, w, h):
    mx, my = margin_xy(w, h)

    x = rng.randint(mx, w - 1 - mx)
    y = rng.randint(my, h - 1 - my)

    return x, y


def sample_point_from_mask(rng, mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise RuntimeError("Cannot sample from empty mask")

    idx = rng.randrange(len(xs))

    return int(xs[idx]), int(ys[idx])


def distance(p1, p2):
    return float(
        np.hypot(
            p2[0] - p1[0],
            p2[1] - p1[1]
        )
    )


def choose_caliper_points(rng, w, h, uterus_mask, mode):
    min_len = min(w, h) * MIN_LINE_FRAC

    def sample_pair():

        if mode == "on_uterus":
            return (
                sample_point_from_mask(rng, uterus_mask),
                sample_point_from_mask(rng, uterus_mask)
            )

        if mode == "partial_on_uterus":

            if rng.random() < 0.5:
                return (
                    sample_point_from_mask(rng, uterus_mask),
                    choose_random_image_point(rng, w, h)
                )

            return (
                choose_random_image_point(rng, w, h),
                sample_point_from_mask(rng, uterus_mask)
            )

        return (
            choose_random_image_point(rng, w, h),
            choose_random_image_point(rng, w, h)
        )

    p1, p2 = sample_pair()

    for _ in range(MAX_RETRIES):

        if distance(p1, p2) >= min_len:
            return p1, p2

        p1, p2 = sample_pair()

    raise RuntimeError(
        f"Could not sample sufficiently long caliper for mode={mode}"
    )


def safe_clamp_point(x, y, w, h):
    mx, my = margin_xy(w, h)

    x = max(
        mx,
        min(w - 1 - mx, int(round(x)))
    )

    y = max(
        my,
        min(h - 1 - my, int(round(y)))
    )

    return x, y


def draw_cross(ax, x, y, arm=5, gap=4):

    ax.plot(
        [x - arm, x - gap],
        [y, y],
        color="black",
        linewidth=2.8,
        zorder=11
    )

    ax.plot(
        [x + gap, x + arm],
        [y, y],
        color="black",
        linewidth=2.8,
        zorder=11
    )

    ax.plot(
        [x, x],
        [y - arm, y - gap],
        color="black",
        linewidth=2.8,
        zorder=11
    )

    ax.plot(
        [x, x],
        [y + gap, y + arm],
        color="black",
        linewidth=2.8,
        zorder=11
    )

    ax.plot(
        [x - arm, x - gap],
        [y, y],
        color="yellow",
        linewidth=1.4,
        zorder=12
    )

    ax.plot(
        [x + gap, x + arm],
        [y, y],
        color="yellow",
        linewidth=1.4,
        zorder=12
    )

    ax.plot(
        [x, x],
        [y - arm, y - gap],
        color="yellow",
        linewidth=1.4,
        zorder=12
    )

    ax.plot(
        [x, x],
        [y + gap, y + arm],
        color="yellow",
        linewidth=1.4,
        zorder=12
    )


def draw_annotation(ax, point_a, point_b):

    ax.plot(
        [point_a[0], point_b[0]],
        [point_a[1], point_b[1]],
        color="yellow",
        linewidth=1,
        linestyle=(0, (1, 3)),
        zorder=10
    )

    draw_cross(
        ax,
        point_a[0],
        point_a[1]
    )

    draw_cross(
        ax,
        point_b[0],
        point_b[1]
    )


def helper_line(p1, p2, w, h):

    x1, y1 = p1
    x2, y2 = p2

    mx = (x1 + x2) / 2.0
    my = (y1 + y2) / 2.0

    dx = x2 - x1
    dy = y2 - y1

    norm = max(
        float(np.hypot(dx, dy)),
        1.0
    )

    px = -dy / norm
    py = dx / norm

    half_len = max(
        15.0,
        norm * 0.18
    )

    hp1 = safe_clamp_point(
        mx - px * half_len,
        my - py * half_len,
        w,
        h
    )

    hp2 = safe_clamp_point(
        mx + px * half_len,
        my + py * half_len,
        w,
        h
    )

    return hp1, hp2


def render_overlay_exact_size(w, h, p1, p2):

    # Tiny epsilon prevents matplotlib/Agg from rounding
    # e.g. 987 px down to 986 because of floating-point precision.
    eps = 1e-4

    fig = Figure(
        figsize=(
            w / DPI + eps,
            h / DPI + eps
        ),
        dpi=DPI,
        frameon=False
    )

    canvas = FigureCanvas(fig)

    fig.patch.set_alpha(0.0)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0.0)

    ax.set_xlim(
        -0.5,
        w - 0.5
    )

    ax.set_ylim(
        h - 0.5,
        -0.5
    )

    ax.set_aspect("auto")
    ax.axis("off")

    draw_annotation(
        ax,
        p1,
        p2
    )

    hp1, hp2 = helper_line(
        p1,
        p2,
        w,
        h
    )

    if hp1 != hp2:
        draw_annotation(
            ax,
            hp1,
            hp2
        )

    canvas.draw()

    rgba = np.asarray(
        canvas.buffer_rgba()
    ).copy()

    fig.clear()

    # The epsilon may theoretically create one extra pixel
    # on unusual image dimensions. In that case only the
    # transparent overlay is cropped, never the ultrasound image.
    if rgba.shape[0] < h or rgba.shape[1] < w:
        raise RuntimeError(
            f"Matplotlib canvas too small: "
            f"expected at least {(h, w)}, "
            f"got {rgba.shape[:2]}"
        )

    if rgba.shape[0] != h or rgba.shape[1] != w:
        rgba = rgba[:h, :w, :]

    if rgba.shape[:2] != (h, w):
        raise RuntimeError(
            f"Final overlay size wrong: "
            f"expected {(h, w)}, "
            f"got {rgba.shape[:2]}"
        )

    return Image.fromarray(
        rgba,
        mode="RGBA"
    )


def add_caliper_without_touching_base(img, p1, p2):

    base = img.convert("RGBA")

    w, h = base.size

    overlay = render_overlay_exact_size(
        w,
        h,
        p1,
        p2
    )

    out = Image.alpha_composite(
        base,
        overlay
    ).convert("RGB")

    if out.size != img.size:
        raise RuntimeError(
            f"Image size changed: "
            f"{img.size} -> {out.size}"
        )

    return out


def has_new_white_pixels(src_img, out_img):

    src = np.asarray(
        src_img.convert("RGB")
    )

    out = np.asarray(
        out_img.convert("RGB")
    )

    src_white = np.all(
        src >= 245,
        axis=-1
    )

    out_white = np.all(
        out >= 245,
        axis=-1
    )

    new_white = np.logical_and(
        out_white,
        ~src_white
    )

    return int(
        new_white.sum()
    )


def main():

    if not IMAGES_TS.is_dir():
        raise FileNotFoundError(
            f"Missing imagesTs:\n{IMAGES_TS}"
        )

    if not LABELS_TS.is_dir():
        raise FileNotFoundError(
            f"Missing labelsTs:\n{LABELS_TS}"
        )

    image_paths = sorted(
        IMAGES_TS.glob("*_0000.png")
    )

    if len(image_paths) != 3304:
        raise RuntimeError(
            f"Expected 3304 test images, "
            f"found {len(image_paths)}"
        )

    old_modes, old_plan_path = load_old_mode_plan()
    reference_plan = load_reference_plan()

    expected_case_ids = {
        case_id_from_image(path)
        for path in image_paths
    }
    reference_case_ids = set(reference_plan)

    missing_reference_cases = sorted(
        expected_case_ids - reference_case_ids
    )
    unexpected_reference_cases = sorted(
        reference_case_ids - expected_case_ids
    )

    if (
        len(reference_plan) != len(image_paths)
        or missing_reference_cases
        or unexpected_reference_cases
    ):
        raise RuntimeError(
            "The exact Dataset007 reference plan does not match "
            "the clean test set. "
            f"Expected {len(image_paths)} cases, "
            f"found {len(reference_plan)}. "
            f"Missing examples: {missing_reference_cases[:5]}. "
            f"Unexpected examples: {unexpected_reference_cases[:5]}."
        )


    print("Source clean root:")
    print(SOURCE_CLEAN_ROOT)

    print()

    print("Output root:")
    print(OUTPUT_ROOT)

    print()

    print("Images:", len(image_paths))

    print(
        "Old mode plan:",
        old_plan_path if old_plan_path else "not found"
    )

    print(
        "Old planned cases:",
        len(old_modes)
    )

    print(
        "Exact reference-plan cases:",
        len(reference_plan)
    )

    print(
        "Random margin fraction:",
        RANDOM_MARGIN_FRAC
    )

    print(
        "Random minimum margin px:",
        RANDOM_MARGIN_MIN_PX
    )

    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Dataset already exists: {OUTPUT_ROOT}")

    OUT_IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    OUT_LABELS.mkdir(
        parents=True,
        exist_ok=True
    )

    counts = {
        k: 0
        for k in PLACEMENT_PROBS
    }

    plan = []

    bad_sizes = []
    new_white_cases = []

    fallback_mode_rng = random.Random(
        SEED
    )

    for idx, img_path in enumerate(
        image_paths,
        1
    ):

        label_path = find_label_for_image(
            img_path
        )

        cid = case_id_from_image(
            img_path
        )

        rng = stable_rng(
            cid
        )

        with Image.open(img_path) as im:
            img = im.convert("RGB")

        with Image.open(label_path) as lab_im:
            label_arr = np.asarray(
                lab_im
            )

        uterus_mask = (
            label_arr == TARGET_CLASS
        )

        uterus_pixels = int(
            uterus_mask.sum()
        )

        if uterus_pixels < UTERUS_MIN_PIXELS:
            raise RuntimeError(
                f"Too few uterus pixels for "
                f"{cid}: {uterus_pixels}"
            )

        reference_case = reference_plan.get(cid)

        if reference_case is not None:
            mode = reference_case["mode"]
        else:
            mode = old_modes.get(cid)

            if mode not in PLACEMENT_PROBS:
                mode = choose_mode(fallback_mode_rng)

        counts[mode] += 1

        w, h = img.size

        if reference_case is not None:
            p1 = tuple(reference_case["p1"])
            p2 = tuple(reference_case["p2"])
        else:
            p1, p2 = choose_caliper_points(
                rng,
                w,
                h,
                uterus_mask,
                mode
            )

        out_img = add_caliper_without_touching_base(
            img,
            p1,
            p2
        )

        if out_img.size != img.size:
            bad_sizes.append(
                (
                    cid,
                    img.size,
                    out_img.size
                )
            )

        new_white = has_new_white_pixels(
            img,
            out_img
        )

        if new_white > 0:
            new_white_cases.append(
                (
                    cid,
                    new_white
                )
            )

        out_img.save(
            OUT_IMAGES / img_path.name
        )

        shutil.copy2(
            label_path,
            OUT_LABELS / label_path.name
        )

        mx, my = margin_xy(
            w,
            h
        )

        plan.append({
            "case": img_path.name,
            "case_id": cid,
            "label": label_path.name,
            "mode": mode,
            "image_size": [w, h],
            "random_margin_px": [mx, my],
            "p1": list(p1),
            "p2": list(p2),
            "rendering":
                "original_training_style_matplotlib_"
                "transparent_overlay_exact_size"
        })

        if idx % 250 == 0:
            print(
                f"{idx}/{len(image_paths)} done"
            )

    if bad_sizes:
        raise RuntimeError(
            f"Size mismatches found: "
            f"{bad_sizes[:5]}"
        )

    if new_white_cases:
        raise RuntimeError(
            f"Unexpected new white pixels: "
            f"{new_white_cases[:5]}"
        )

    dataset_json_src = (
        SOURCE_CLEAN_ROOT /
        "dataset.json"
    )

    if dataset_json_src.exists():
        shutil.copy2(
            dataset_json_src,
            OUTPUT_ROOT / "dataset.json"
        )

    metadata = {
        "seed": SEED,
        "target_class": TARGET_CLASS,
        "target_organ": "Uterus",
        "placement_probs": PLACEMENT_PROBS,
        "counts": counts,
        "random_margin_fraction":
            RANDOM_MARGIN_FRAC,
        "random_margin_min_px":
            RANDOM_MARGIN_MIN_PX,
        "min_line_fraction":
            MIN_LINE_FRAC,
        "old_mode_plan_reused":
            bool(old_modes),
        "old_mode_plan_source":
            str(old_plan_path)
            if old_plan_path
            else None,
        "rendering": {
            "style":
                "exact original training-set "
                "draw_cross and draw_annotation parameters",
            "base_image":
                "not re-rendered; transparent "
                "Matplotlib overlay alpha-composited "
                "onto original RGB image",
            "resize": "none",
            "canvas_size_check":
                "strict exact width/height"
        },
        "cases": plan
    }

    with open(
        OUTPUT_ROOT / "random_caliper_plan.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    print()
    print("DONE")

    print(
        "imagesTs:",
        len(
            list(
                OUT_IMAGES.glob(
                    "*_0000.png"
                )
            )
        )
    )

    print(
        "labelsTs:",
        len(
            list(
                OUT_LABELS.glob(
                    "*.png"
                )
            )
        )
    )

    print(
        "counts:",
        counts
    )

    print(
        "bad_size: 0"
    )

    print(
        "new_white_created: 0"
    )

    print(
        "Output:",
        OUTPUT_ROOT
    )


if __name__ == "__main__":
    main()
