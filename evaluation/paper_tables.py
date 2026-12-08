#!/usr/bin/env python3
"""Compute the paper's patient-weighted Dice tables from saved frame scores."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "data_generation/metadata/Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_EXACTSTYLE_random_caliper_plan.json"
SUBSET = REPO / "splits/uterus_caliper_case_ids.txt"
REFERENCE = REPO / "results/paper_table_fold_reference.csv"
ORGANS = ("anus", "rectum", "uterus")
CONDITIONS = ("clean", "corrupt", "randomized")
FOLD_COLUMNS = ("table", "model", "condition", "fold", "patient_weighted_dice")
MODELS = {
    "nnunet_clean": ("nnunet_eval/clean5fold_on_clean_and_corrupt",
                     "nnunet_eval/clean_trained_5fold_on_random_EXACTSTYLE"),
    "nnunet_corrupt": ("nnunet_eval/corrupt_trained_5fold_on_clean_and_corrupt",
                       "nnunet_eval/corrupt_trained_5fold_on_random_EXACTSTYLE"),
    "swin_clean": ("swin_results/clean_rgb_5fold_nnunet_aug_eval",
                    "swin_results/clean_rgb_5fold_nnunet_aug_eval/random_uterus_calipers_EXACTSTYLE"),
    "swin_corrupt": ("swin_results/corrupt_rgb_5fold_nnunet_aug_v2_eval",
                      "swin_results/corrupt_rgb_5fold_nnunet_aug_v2_eval/random_uterus_calipers_EXACTSTYLE"),
}


def case_name(value):
    name = value.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"(\.nii\.gz|\.png|\.nii|\.tiff?)$", "", name)
    name = name.removesuffix("_0000")
    if not re.fullmatch(r"P\d+_frame_\d+", name):
        raise ValueError(f"Unrecognized case ID: {name}")
    return name


def score(value):
    if value is None or str(value).strip().lower() in {"", "none", "nan", "null"}:
        return None
    x = float(value)
    if not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError(f"Unexpected Dice value: {x}")
    return x


def frame_rows(folder):
    case_csv = folder / "case_metrics.csv"
    summary = folder / "summary.json"
    if case_csv.is_file():
        with case_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identity = row.get("case_id") or row["case"]
                organs = [score(row[f"{o}_dice"]) for o in ORGANS]
                saved = row.get("mean_fg_dice")
                yield case_name(identity), organs, saved
    elif summary.is_file():
        entries = json.loads(summary.read_text())["metric_per_case"]
        for row in entries:
            identity = row.get("reference_file") or row["prediction_file"]
            organs = [score(row["metrics"][str(i)]["Dice"]) for i in range(1, 4)]
            yield case_name(identity), organs, None
    else:
        raise FileNotFoundError(f"No case_metrics.csv or per-case summary.json in {folder}")


def load_frames(folder, expected):
    frames = {}
    for case, organs, saved in frame_rows(folder):
        if case in frames:
            raise ValueError(f"Duplicate case {case} in {folder}")
        valid = [x for x in organs if x is not None]
        fg = mean(valid) if valid else None
        if saved is not None:
            reported = score(saved)
            if ((reported is None) != (fg is None)
                or (fg is not None and abs(reported - fg) > 1e-7)):
                raise ValueError(f"Stored foreground Dice does not match organ scores: {folder}, {case}")
            fg = reported
        frames[case] = fg, organs[2]
    if set(frames) != expected:
        raise ValueError(f"Test case mismatch in {folder}: "
                         f"{len(expected - frames.keys())} missing, "
                         f"{len(frames.keys() - expected)} unexpected")
    return frames


def patient_mean(frames, cases, metric):
    patients = defaultdict(list)
    for case in sorted(cases):
        value = frames[case][metric]
        if value is not None:
            patients[case.split("_", 1)[0]].append(value)
    if len(patients) != 22:
        raise ValueError(f"Expected valid Dice for 22 test patients; found {len(patients)}")
    return mean(mean(frame_scores) for frame_scores in patients.values())


def compute_folds(root):
    plan = json.loads(PLAN.read_text())["cases"]
    test = {case_name(row["case_id"]) for row in plan}
    matched = {case_name(row) for row in SUBSET.read_text().splitlines() if row.strip()}
    if len(test) != 3304 or len(matched) != 1178 or not matched.issubset(test):
        raise ValueError("Unexpected test or matched-case manifest")
    for model, (baseline, randomized) in MODELS.items():
        for condition in CONDITIONS:
            run = root / randomized if condition == "randomized" else root / baseline / condition
            for fold in range(5):
                frames = load_frames(run / f"fold{fold}", test)
                if condition != "randomized":
                    yield ("1", model, condition, fold, patient_mean(frames, test, 0))
                yield ("2", model, condition, fold, patient_mean(frames, matched, 1))


def load_reference(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [(r["table"], r["model"], r["condition"], int(r["fold"]),
                 float(r["patient_weighted_dice"])) for r in csv.DictReader(stream)]


def table_rows(folds):
    groups = defaultdict(dict)
    for table, model, condition, fold, value in folds:
        if fold in groups[table, model, condition] or score(value) is None:
            raise ValueError(f"Duplicate fold or invalid Dice: {table}/{model}/{condition}/{fold}")
        groups[table, model, condition][fold] = value
    for table in ("1", "2"):
        for model in MODELS:
            applicable = CONDITIONS[:2] if table == "1" else CONDITIONS
            means = {}
            for condition in applicable:
                values = groups[table, model, condition]
                if set(values) != set(range(5)):
                    raise ValueError(f"Incomplete fold set: {table}/{model}/{condition}")
                means[condition] = mean(values.values())
                yield (table, model, "aligned" if table == "2" and condition == "corrupt" else condition,
                       means[condition], stdev(values.values()))
            if table == "1":
                yield (table, model, "abs_delta", abs(means["corrupt"] - means["clean"]), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--work-root", type=Path, help="Read frame metrics created by the Slurm evaluation jobs.")
    source.add_argument("--reference", action="store_true", help="Read saved patient-weighted fold scores; no inference required.")
    parser.add_argument("--out", type=Path, help="Write full precision results as CSV; otherwise print the paper rounding.")
    args = parser.parse_args()
    folds = load_reference(REFERENCE) if args.reference else compute_folds(args.work_root)
    rows = list(table_rows(folds))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("table", "model", "condition", "mean", "sample_sd"))
            writer.writerows(rows)
    else:
        for table, model, condition, avg, sd in rows:
            spread = "" if sd is None else f" +/- {sd:.3f}"
            print(f"{table}  {model:15} {condition:10}  {avg:.3f}{spread}")


if __name__ == "__main__":
    main()
