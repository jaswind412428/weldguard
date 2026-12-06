"""Select and visualize surface false positives from existing HWD validation predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw

from audit_v9_hwd import CLASSES, COLORS
from evaluate_locany_predictions import iou
from evaluate_locany_v9_hwd import IOU, REPO, SEED, data_file, load_split, read_json
from prepare_locany_v9_hwd import dump


MODELS = {
    "V9": "locany_hwd_v9_val_diagnostics/v9/predictions.jsonl",
    "V9-LOC-CONTROL": "locany_hwd_v9_loc_pilot_val/v9-loc-control/predictions.jsonl",
    "V9-LOC-CROP": "locany_hwd_v9_loc_pilot_val/v9-loc-crop/predictions.jsonl",
}
GROUPS = {"both_finetunes": 8, "crop_only": 8, "also_in_v9": 4}
PALETTE = dict(zip(CLASSES, COLORS))


def read_predictions(path: Path, model: str, validation: dict) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {row["image"]: row["predictions"] for row in rows}
    if len(rows) != len(result) or result.keys() != validation.keys():
        raise ValueError(f"{path} does not contain the 326 locked HWD validation images")
    for row in rows:
        if row["model"] != model or row["ground_truth"] != validation[row["image"]]["ground_truth"]:
            raise ValueError(f"Model label or GT differs from the validation run: {path} / {row['image']}")
    return result


def nonoverlapping_surface(predictions: list[dict], truth: list[dict]) -> list[dict]:
    return [prediction for prediction in predictions if prediction["class"] == "surface"
            and all(iou(prediction["box_01"], gt["box_01"]) == 0 for gt in truth)]


def select_cases(validation: dict, predictions: dict) -> dict:
    totals = Counter()
    pools = {group: [] for group in GROUPS}
    for name, target in validation.items():
        by_model = {model: predictions[model][name] for model in MODELS}
        errors = {model: nonoverlapping_surface(boxes, target["ground_truth"])
                  for model, boxes in by_model.items()}
        totals.update({model: len(boxes) for model, boxes in errors.items()})
        for candidate in errors["V9-LOC-CROP"]:
            coord = candidate["box_01"]
            baseline = max((iou(coord, box["box_01"]) for box in errors["V9"]), default=0.0)
            control = max((iou(coord, box["box_01"]) for box in errors["V9-LOC-CONTROL"]), default=0.0)
            group = "also_in_v9" if baseline >= IOU else "both_finetunes" if control >= IOU else "crop_only"
            pools[group].append({"image": name, "group": group, "candidate": coord,
                                 "v9_overlap": round(baseline, 4), "control_overlap": round(control, 4),
                                 "predictions": by_model})

    rng = random.Random(SEED)
    used = set()
    selected = []

    def sample(pool: list[dict], cap: int) -> None:
        for row in pool:
            if len(selected) == cap:
                break
            if row["image"] not in used:
                used.add(row["image"])
                selected.append(row)

    for group, quota in GROUPS.items():
        rng.shuffle(pools[group])
        sample(pools[group], len(selected) + quota)
    remainder = [case for pool in pools.values() for case in pool if case["image"] not in used]
    rng.shuffle(remainder)
    sample(remainder, sum(GROUPS.values()))
    if not selected:
        raise ValueError("No crop surface prediction has zero overlap with all existing GT")
    return {"totals": dict(totals), "group_counts": {key: len(rows) for key, rows in pools.items()},
            "cases": selected}


def draw_panel(image: Image.Image, title: str, boxes: list[dict],
               candidate: list | None = None) -> Image.Image:
    panel = Image.new("RGB", (412, 420), "#17202b")
    draw = ImageDraw.Draw(panel)
    with image.copy() as photo:
        photo.thumbnail((400, 392), Image.Resampling.LANCZOS)
        x, y = (panel.width - photo.width) // 2, 25 + (392 - photo.height) // 2
        panel.paste(photo, (x, y))

        def coords(box: list) -> tuple:
            a, b, c, d = box
            return (x + round(a * (photo.width - 1)), y + round(b * (photo.height - 1)),
                    x + round(c * (photo.width - 1)), y + round(d * (photo.height - 1)))

        for box in boxes:
            rect = coords(box["box_01"])
            color = PALETTE[box["class"]]
            draw.rectangle(rect, outline=color, width=2)
            draw.text((rect[0], max(y, rect[1] - 12)), box["class"], fill=color,
                      stroke_width=1, stroke_fill="black")
        if candidate is not None:
            draw.rectangle(coords(candidate), outline="#ff40d7", width=3)
    draw.text((9, 7), title, fill="white")
    return panel


def render_case(data: Path, row: dict, truth: list, dest: Path) -> None:
    coord = row["candidate"]
    with Image.open(data_file(data, row["image"])) as raw, raw.convert("RGB") as image:
        x1, y1, x2, y2 = (round(value * axis) for value, axis
                          in zip(coord, (image.width, image.height, image.width, image.height)))
        margin = max(30, round(max(x2 - x1, y2 - y1) * 0.6))
        bounds = (max(0, x1 - margin), max(0, y1 - margin),
                  min(image.width, x2 + margin), min(image.height, y2 + margin))
        with image.crop(bounds) as detail, Image.new("RGB", (1236, 840)) as board:
            panes = [(image, "Original", [], None), (detail, "Unmarked detail", [], None),
                     (image, "Existing GT", truth, coord)]
            panes.extend((image, model, row["predictions"][model], coord) for model in MODELS)
            for index, inputs in enumerate(panes):
                with draw_panel(*inputs) as panel:
                    board.paste(panel, (412 * (index % 3), 420 * (index // 3)))
            board.save(dest, quality=92)


def write_audit(data: Path, validation: dict, audit: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    export = output / "surface_audit_cases.json"
    if export.is_file() and read_json(export) != audit:
        raise ValueError(f"Existing audit selections differ. Use a new --output directory: {output}")
    dump(export, audit)
    image_dir = output / "compare"
    image_dir.mkdir(exist_ok=True)
    review = []
    for index, row in enumerate(audit["cases"], 1):
        target = validation[row["image"]]
        coord = row["candidate"]
        if (set(row["predictions"]) != set(MODELS) or
                {"class": "surface", "box_01": coord} not in
                nonoverlapping_surface(row["predictions"]["V9-LOC-CROP"], target["ground_truth"])):
            raise ValueError(f"Audit candidate is not a nonoverlapping crop surface prediction: {row['image']}")
        filename = f"{index:02d}_{row['group']}.jpg"
        render_case(data, row, target["ground_truth"], image_dir / filename)
        review.append({"case": index, "comparison": f"compare/{filename}", "image": row["image"],
                       "group": row["group"], "candidate": json.dumps(coord),
                       "review": "", "notes": ""})
    path = output / "review.csv"
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=review[0].keys())
            writer.writeheader()
            writer.writerows(review)
    lines = ["HWD validation surface candidates with zero overlap to any GT",
             *(f"{model}: {audit['totals'][model]}" for model in MODELS),
             "", "Crop candidates by overlap with another model's similar error (IoU >= 0.2)",
             *(f"{group}: {audit['group_counts'][group]}" for group in GROUPS),
             "", f"Selected {len(review)} different images for qualitative review.",
             "Pink outlines mark the crop-model candidate.",
             "Review options: plausible_unlabeled_defect, confirmed_false_positive, uncertain.",
             "Sample selection is stratified; review counts do not estimate overall error percentages."]
    report = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(report, encoding="utf-8")
    print(report + f"Saved {export}", end="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/v9/hwd_811")
    parser.add_argument("--runs", type=Path, default=REPO / "runs/vlm")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--from-cases", type=Path, help="Recreate pictures locally from prediction-only JSON")
    args = parser.parse_args()
    data = args.data.resolve()
    validation = load_split(data, read_json(data / "summary.json"), "val")
    split_json = json.dumps(read_json(data / "split_manifest.json"), sort_keys=True, separators=(",", ":"))
    manifest = sha256(split_json.encode("utf-8")).hexdigest()
    if args.from_cases:
        audit = read_json(args.from_cases)
        if (audit["split_sha256"] != manifest or not 1 <= len(audit["cases"]) <= sum(GROUPS.values())
                or any(row["group"] not in GROUPS for row in audit["cases"])):
            raise ValueError("Audit selections do not match the HWD validation split")
    else:
        predictions = {label: read_predictions(args.runs / relative, label, validation)
                       for label, relative in MODELS.items()}
        audit = select_cases(validation, predictions)
        audit["split_sha256"] = manifest
    write_audit(data, validation, audit, args.output or args.runs / "locany_hwd_v9_surface_audit")


if __name__ == "__main__":
    main()
