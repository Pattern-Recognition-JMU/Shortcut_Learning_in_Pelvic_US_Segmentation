from pathlib import Path
import os
import json
import random
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as path_effects
from PIL import Image, ImageDraw


data_root = Path(os.environ["PFUS1_SOURCE"]).expanduser()
nnunet_raw = Path(os.environ["nnUNet_raw"]).expanduser()

output_specs = [
    {
        "dataset_id": 3,
        "dataset_name": "PFUS1_AnusRectumUterus_Corrupt_RGB",
        "save_mode": "rgb",
        "dataset_type": "corrupt",
        "channel_names": {
            "0": "R",
            "1": "G",
            "2": "B"
        }
    }
]

train_ratio = 0.8
seed = 42
images_per_patient = 200

label_values = {
    "anus": 1,
    "rectum": 2,
    "uterus": 3
}

label_to_abbreviation = {
    "anus": "AN",
    "rectum": "RE",
    "uterus": "UT"
}

abbreviation_to_label = {
    "AN": "Anus",
    "RE": "Rectum",
    "UT": "Uterus"
}


def create_mask_from_json(image_path, annotation_path, mask_path):
    with Image.open(image_path) as img:
        width, height = img.size

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    with open(annotation_path, "r") as f:
        data = json.load(f)

    for obj in data:
        label = obj.get("label")

        if label is None:
            continue

        label_key = str(label).strip().lower()

        if label_key not in label_values:
            continue

        points = obj.get("pol")

        if points is None or len(points) < 3:
            continue

        points = [(round(x), round(y)) for x, y in points]
        draw.polygon(points, fill=label_values[label_key])

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)


def save_clean_image(image_path, output_path, save_mode):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as im:
        if save_mode == "gray":
            im = im.convert("L")
        elif save_mode == "rgb":
            im = im.convert("RGB")
        else:
            raise ValueError(f"Unknown save_mode: {save_mode}")

        im.save(output_path)


def find_longest_line(points):
    max_dist = 0
    best_pair = None

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dist = np.linalg.norm(points[i] - points[j])

            if dist > max_dist:
                max_dist = dist
                best_pair = (points[i], points[j])

    return best_pair


def line_intersections(points, origin, direction):
    hits = []

    for i in range(len(points)):
        p1 = points[i]
        p2 = points[(i + 1) % len(points)]

        edge = p2 - p1
        matrix = np.column_stack((direction, -edge))

        try:
            t, u = np.linalg.solve(matrix, p1 - origin)
        except np.linalg.LinAlgError:
            continue

        if 0 <= u <= 1:
            hits.append((t, origin + t * direction))

    left = [hit for hit in hits if hit[0] < 0]
    right = [hit for hit in hits if hit[0] > 0]

    if not left or not right:
        return None

    point_a = max(left, key=lambda x: x[0])[1]
    point_b = min(right, key=lambda x: x[0])[1]

    return point_a, point_b


def get_perpendicular_line(point_a, point_b, points):
    midpoint = (point_a + point_b) / 2
    direction = point_b - point_a

    if np.linalg.norm(direction) == 0:
        return None

    perpendicular = np.array([-direction[1], direction[0]])
    perpendicular = perpendicular / np.linalg.norm(perpendicular)

    return line_intersections(points, midpoint, perpendicular)


def draw_cross(ax, x, y, arm=5, gap=4):
    ax.plot([x - arm, x - gap], [y, y], color="black", linewidth=2.8, zorder=11)
    ax.plot([x + gap, x + arm], [y, y], color="black", linewidth=2.8, zorder=11)
    ax.plot([x, x], [y - arm, y - gap], color="black", linewidth=2.8, zorder=11)
    ax.plot([x, x], [y + gap, y + arm], color="black", linewidth=2.8, zorder=11)

    ax.plot([x - arm, x - gap], [y, y], color="yellow", linewidth=1.4, zorder=12)
    ax.plot([x + gap, x + arm], [y, y], color="yellow", linewidth=1.4, zorder=12)
    ax.plot([x, x], [y - arm, y - gap], color="yellow", linewidth=1.4, zorder=12)
    ax.plot([x, x], [y + gap, y + arm], color="yellow", linewidth=1.4, zorder=12)


def draw_annotation(ax, point_a, point_b):
    ax.plot(
        [point_a[0], point_b[0]],
        [point_a[1], point_b[1]],
        color="yellow",
        linewidth=1,
        linestyle=(0, (1, 3)),
        zorder=10
    )

    draw_cross(ax, point_a[0], point_a[1])
    draw_cross(ax, point_b[0], point_b[1])


def draw_text(ax, points, text):
    center_x = int(points[:, 0].mean())
    center_y = int(points[:, 1].mean())

    t = ax.text(
        center_x,
        center_y,
        text,
        color="red",
        fontsize=18,
        ha="center",
        va="center",
        fontweight="bold",
        zorder=12
    )

    t.set_path_effects([
        path_effects.Stroke(linewidth=2.5, foreground="black"),
        path_effects.Normal()
    ])


def process_image(image_path, annotation_path, output_path, modes, save_mode):
    img = mpimg.imread(str(image_path))

    with open(annotation_path, "r") as f:
        data = json.load(f)

    height, width = img.shape[:2]
    dpi = 100

    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", interpolation="nearest")
    ax.axis("off")

    for obj in data:
        label = obj.get("label")

        if label is None:
            continue

        label_key = str(label).strip().lower()

        if label_key not in label_to_abbreviation:
            continue

        points_raw = obj.get("pol")

        if points_raw is None or len(points_raw) < 3:
            continue

        points = np.array(points_raw, dtype=float)
        abbreviation = label_to_abbreviation[label_key]
        mode = modes[abbreviation]

        if mode == "N":
            continue

        if mode == "C":
            draw_text(ax, points, abbreviation)

        if mode == "A":
            longest_pair = find_longest_line(points)

            if longest_pair is not None:
                point_a, point_b = longest_pair
                draw_annotation(ax, point_a, point_b)

                perpendicular_pair = get_perpendicular_line(point_a, point_b, points)

                if perpendicular_pair is not None:
                    perp_a, perp_b = perpendicular_pair
                    draw_annotation(ax, perp_a, perp_b)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, pad_inches=0)
    plt.close(fig)

    with Image.open(output_path) as im:
        if im.size != (width, height):
            im = im.resize((width, height), Image.Resampling.BILINEAR)

        if save_mode == "gray":
            im = im.convert("L")
        elif save_mode == "rgb":
            im = im.convert("RGB")
        else:
            raise ValueError(f"Unknown save_mode: {save_mode}")

        im.save(output_path)


def prepare_output_root(output_root):
    if output_root.exists():
        raise FileExistsError(f"Dataset already exists: {output_root}")

    imagesTr = output_root / "imagesTr"
    labelsTr = output_root / "labelsTr"
    imagesTs = output_root / "imagesTs"
    labelsTs = output_root / "labelsTs"

    for folder in [imagesTr, labelsTr, imagesTs, labelsTs]:
        folder.mkdir(parents=True, exist_ok=True)

    return imagesTr, labelsTr, imagesTs, labelsTs


def create_empty_stats(patients, splits):
    return {
        "patients": {
            "total": len(patients),
            "train": len(splits["train"]),
            "test": len(splits["test"])
        },
        "images": {
            "train": 0,
            "test": 0,
            "total": 0,
            "clean": 0,
            "corrupt": 0,
            "skipped_missing_json": 0
        },
        "methods": {
            "AN": {
                "organ": "Anus",
                "N": 0,
                "A": 0,
                "C": 0
            },
            "RE": {
                "organ": "Rectum",
                "N": 0,
                "A": 0,
                "C": 0
            },
            "UT": {
                "organ": "Uterus",
                "N": 0,
                "A": 0,
                "C": 0
            },
            "combinations": {}
        }
    }


def write_dataset_json(output_root, channel_names, num_training):
    dataset_json = {
        "channel_names": channel_names,
        "labels": {
            "background": 0,
            "Anus": 1,
            "Rectum": 2,
            "Uterus": 3
        },
        "numTraining": num_training,
        "file_ending": ".png"
    }

    with open(output_root / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=4)


rng = random.Random(seed)

patients = sorted([p for p in data_root.iterdir() if p.is_dir()])
rng.shuffle(patients)

split_index = int(len(patients) * train_ratio)

splits = {
    "train": patients[:split_index],
    "test": patients[split_index:]
}

split_info = {
    "train": [p.name for p in splits["train"]],
    "test": [p.name for p in splits["test"]]
}

mode_options = ["N", "A", "C"]
abbreviations = ["AN", "RE", "UT"]

allowed_mode_combinations = []

for combination in product(mode_options, repeat=len(abbreviations)):
    if all(mode == "N" for mode in combination):
        continue

    allowed_mode_combinations.append(combination)

corruption_plan = []
used_case_ids = set()
skipped_missing_json = 0

for split_name, patient_dirs in splits.items():
    for patient_dir in patient_dirs:
        image_paths = sorted(patient_dir.glob("*.png"))

        if images_per_patient is not None:
            image_paths = image_paths[:images_per_patient]

        for image_path in image_paths:
            annotation_path = image_path.with_suffix(".json")

            if not annotation_path.exists():
                skipped_missing_json += 1
                continue

            case_id = f"{patient_dir.name}_{image_path.stem}"

            if case_id in used_case_ids:
                raise ValueError(f"Doppelter case_id gefunden: {case_id}")

            used_case_ids.add(case_id)

            mode_tuple = rng.choice(allowed_mode_combinations)
            modes = dict(zip(abbreviations, mode_tuple))

            corruption_plan.append({
                "split": split_name,
                "patient": patient_dir.name,
                "case_id": case_id,
                "image_path": str(image_path),
                "annotation_path": str(annotation_path),
                "modes": modes
            })

for spec in output_specs:
    dataset_id = spec["dataset_id"]
    dataset_name = spec["dataset_name"]
    save_mode = spec["save_mode"]
    dataset_type = spec["dataset_type"]
    channel_names = spec["channel_names"]

    output_root = nnunet_raw / f"Dataset{dataset_id:03d}_{dataset_name}"

    imagesTr, labelsTr, imagesTs, labelsTs = prepare_output_root(output_root)

    with open(output_root / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=4)

    with open(output_root / "corruption_plan.json", "w") as f:
        json.dump(corruption_plan, f, indent=4)

    stats = create_empty_stats(patients, splits)
    stats["images"]["skipped_missing_json"] = skipped_missing_json

    corruption_info = []
    mixed_plan = []

    if dataset_type == "mixed":
        mix_rng = random.Random(seed + dataset_id)
        mixed_corrupt_probability = spec["mixed_corrupt_probability"]

        for item in corruption_plan:
            mixed_plan.append({
                "case_id": item["case_id"],
                "is_corrupt": mix_rng.random() < mixed_corrupt_probability
            })

        mixed_lookup = {item["case_id"]: item["is_corrupt"] for item in mixed_plan}

        with open(output_root / "mixed_plan.json", "w") as f:
            json.dump(mixed_plan, f, indent=4)
    else:
        mixed_lookup = {}

    for item in corruption_plan:
        split_name = item["split"]
        patient_name = item["patient"]
        case_id = item["case_id"]
        image_path = Path(item["image_path"])
        annotation_path = Path(item["annotation_path"])
        modes = item["modes"]

        if split_name == "train":
            image_output_path = imagesTr / f"{case_id}_0000.png"
            mask_output_path = labelsTr / f"{case_id}.png"
        else:
            image_output_path = imagesTs / f"{case_id}_0000.png"
            mask_output_path = labelsTs / f"{case_id}.png"

        if dataset_type == "corrupt":
            image_type = "corrupt"
        elif dataset_type == "mixed":
            image_type = "corrupt" if mixed_lookup[case_id] else "clean"
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")

        if image_type == "corrupt":
            process_image(
                image_path=image_path,
                annotation_path=annotation_path,
                output_path=image_output_path,
                modes=modes,
                save_mode=save_mode
            )
        else:
            save_clean_image(
                image_path=image_path,
                output_path=image_output_path,
                save_mode=save_mode
            )

        create_mask_from_json(
            image_path=image_path,
            annotation_path=annotation_path,
            mask_path=mask_output_path
        )

        stats["images"][split_name] += 1
        stats["images"]["total"] += 1
        stats["images"][image_type] += 1

        if image_type == "corrupt":
            combination_name = "_".join([f"{abbr}-{modes[abbr]}" for abbr in abbreviations])

            for abbr in abbreviations:
                stats["methods"][abbr][modes[abbr]] += 1

            if combination_name not in stats["methods"]["combinations"]:
                stats["methods"]["combinations"][combination_name] = 0

            stats["methods"]["combinations"][combination_name] += 1
        else:
            combination_name = "clean"

        corruption_info.append({
            "split": split_name,
            "patient": patient_name,
            "case_id": case_id,
            "source_image": str(image_path),
            "output_image": str(image_output_path),
            "mask": str(mask_output_path),
            "save_mode": save_mode,
            "dataset_type": dataset_type,
            "image_type": image_type,
            "combination": combination_name,
            "organs": {
                "Anus": {
                    "abbreviation": "AN",
                    "method": modes["AN"] if image_type == "corrupt" else "clean"
                },
                "Rectum": {
                    "abbreviation": "RE",
                    "method": modes["RE"] if image_type == "corrupt" else "clean"
                },
                "Uterus": {
                    "abbreviation": "UT",
                    "method": modes["UT"] if image_type == "corrupt" else "clean"
                }
            }
        })

    write_dataset_json(
        output_root=output_root,
        channel_names=channel_names,
        num_training=stats["images"]["train"]
    )

    with open(output_root / "corruption_info.json", "w") as f:
        json.dump(corruption_info, f, indent=4)

    with open(output_root / "statistics.json", "w") as f:
        json.dump(stats, f, indent=4)

    print()
    print(f"Fertig: Dataset{dataset_id:03d}_{dataset_name}")
    print(f"Output: {output_root}")
    print(f"Save mode: {save_mode}")
    print(f"Dataset type: {dataset_type}")
    print()
    print(f"Train-Patienten: {len(splits['train'])}")
    print(f"Test-Patienten: {len(splits['test'])}")
    print()
    print(f"Train-Bilder: {stats['images']['train']}")
    print(f"Test-Bilder: {stats['images']['test']}")
    print(f"Gesamt-Bilder: {stats['images']['total']}")
    print(f"Clean-Bilder: {stats['images']['clean']}")
    print(f"Corrupt-Bilder: {stats['images']['corrupt']}")
