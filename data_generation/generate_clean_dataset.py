from pathlib import Path
import os
import json
import random
from PIL import Image, ImageDraw


data_root = Path(os.environ["PFUS1_SOURCE"]).expanduser()
nnunet_raw = Path(os.environ["nnUNet_raw"]).expanduser()

dataset_id = 6
dataset_name = "PFUS1_AnusRectumUterus_Clean_RGB"
output_root = nnunet_raw / f"Dataset{dataset_id:03d}_{dataset_name}"
if output_root.exists():
    raise FileExistsError(f"Dataset already exists: {output_root}")

train_ratio = 0.8
seed = 42
images_per_patient = 200

label_values = {
    "anus": 1,
    "rectum": 2,
    "uterus": 3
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

        label = label.strip().lower()

        if label not in label_values:
            continue

        points = obj["pol"]
        points = [(round(x), round(y)) for x, y in points]

        draw.polygon(points, fill=label_values[label])

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)


random.seed(seed)

patients = sorted([p for p in data_root.iterdir() if p.is_dir()])
random.shuffle(patients)

split_index = int(len(patients) * train_ratio)

splits = {
    "train": patients[:split_index],
    "test": patients[split_index:]
}

imagesTr = output_root / "imagesTr"
labelsTr = output_root / "labelsTr"
imagesTs = output_root / "imagesTs"
labelsTs = output_root / "labelsTs"

for folder in [imagesTr, labelsTr, imagesTs, labelsTs]:
    folder.mkdir(parents=True, exist_ok=True)

split_info = {
    "train": [p.name for p in splits["train"]],
    "test": [p.name for p in splits["test"]]
}

stats = {
    "patients": {
        "total": len(patients),
        "train": len(splits["train"]),
        "test": len(splits["test"])
    },
    "images": {
        "train": 0,
        "test": 0,
        "total": 0
    },
    "labels": {
        "background": 0,
        "Anus": 1,
        "Rectum": 2,
        "Uterus": 3
    },
    "save_mode": "rgb"
}

for split_name, patient_dirs in splits.items():
    for patient_dir in patient_dirs:
        image_paths = sorted(patient_dir.glob("*.png"))

        if images_per_patient is not None:
            image_paths = image_paths[:images_per_patient]

        for image_path in image_paths:
            annotation_path = image_path.with_suffix(".json")
            case_id = f"{patient_dir.name}_{image_path.stem}"

            if split_name == "train":
                image_output_path = imagesTr / f"{case_id}_0000.png"
                mask_output_path = labelsTr / f"{case_id}.png"
            else:
                image_output_path = imagesTs / f"{case_id}_0000.png"
                mask_output_path = labelsTs / f"{case_id}.png"

            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.save(image_output_path)

            create_mask_from_json(image_path, annotation_path, mask_output_path)

            stats["images"][split_name] += 1
            stats["images"]["total"] += 1


dataset_json = {
    "channel_names": {
        "0": "R",
        "1": "G",
        "2": "B"
    },
    "labels": {
        "background": 0,
        "Anus": 1,
        "Rectum": 2,
        "Uterus": 3
    },
    "numTraining": stats["images"]["train"],
    "file_ending": ".png"
}

with open(output_root / "dataset.json", "w") as f:
    json.dump(dataset_json, f, indent=4)

with open(output_root / "split_info.json", "w") as f:
    json.dump(split_info, f, indent=4)

with open(output_root / "statistics.json", "w") as f:
    json.dump(stats, f, indent=4)

print(f"Dataset gespeichert in: {output_root}")
print(f"Train-Bilder: {stats['images']['train']}")
print(f"Test-Bilder: {stats['images']['test']}")
print(f"Gesamt-Bilder: {stats['images']['total']}")
print("Fertig.")
