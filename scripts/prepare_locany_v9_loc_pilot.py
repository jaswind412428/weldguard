"""Prepare matched whole-image and crop continuations from the trained V9 export."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

from evaluate_locany_v9_hwd import data_file, read_json, training_export
from prepare_locany_v9_hwd import checksum, dump, make_record


REPO = Path(__file__).resolve().parents[1]
ARMS = ("v9-loc-control", "v9-loc-crop")
SEED = 42
CROP = 512
PAIRS = 300


def crop_for_boxes(boxes: list, width: int, height: int) -> tuple | None:
    if min(width, height) < CROP or (width, height) == (CROP, CROP):
        return None
    raw = [(cls, x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000)
           for cls, x1, y1, x2, y2 in boxes]
    options = []
    for cls, x1, y1, x2, y2 in raw:
        if cls != 1:
            continue
        x = min(width - CROP, max(0, round((x1 + x2 - CROP) / 2)))
        y = min(height - CROP, max(0, round((y1 + y2 - CROP) / 2)))
        right, bottom = x + CROP, y + CROP
        if not (x <= x1 < x2 <= right and y <= y1 < y2 <= bottom):
            continue
        visible = [(label, a, b, c, d) for label, a, b, c, d in raw
                   if min(c, right) > max(a, x) and min(d, bottom) > max(b, y)]
        if not all(x <= a < c <= right and y <= b < d <= bottom for _, a, b, c, d in visible):
            continue
        coords = tuple(sorted(
            ((label, round((a - x) * 1000 / CROP), round((b - y) * 1000 / CROP),
              round((c - x) * 1000 / CROP), round((d - y) * 1000 / CROP))
             for label, a, b, c, d in visible), key=lambda box: (*box[1:], box[0])))
        if all(0 <= a < c <= 1000 and 0 <= b < d <= 1000 for _, a, b, c, d in coords):
            options.append(((x, y, right, bottom), coords))
    return max(options, key=lambda item: (sum(box[0] == 1 for box in item[1]), len(item[1]))) if options else None


def prepare(data: Path, output: Path, base: Path) -> None:
    data, output, base = data.resolve(), output.resolve(), base.resolve()
    manifest = data / "split_manifest.json"
    original_summary = read_json(data / "summary.json")
    base_export = training_export(base, original_summary, "v9")
    source_annotation = data / "v9/train.jsonl"
    if checksum(source_annotation, "sha256") != original_summary["recipes"]["v9"]["train"]["sha256"]:
        raise ValueError("V9 source training rows do not match the saved data summary")
    signature = {"split_sha256": checksum(manifest, "sha256"),
                 "v9_data_sha256": checksum(data / "summary.json", "sha256"),
                 "builder_sha256": checksum(Path(__file__), "sha256"), "base_export": base_export,
                 "seed": SEED, "crop_size": CROP, "samples_per_view": PAIRS}
    if output.exists():
        existing = read_json(output / "summary.json")
        if existing["signature"] != signature:
            raise ValueError(f"Existing pilot data has a different signature: {output}")
        for arm in ARMS:
            if checksum(output / arm / "train.jsonl", "sha256") != existing["recipes"][arm]["train"]["sha256"]:
                raise ValueError(f"Pilot annotation changed: {arm}")
        print(f"Reusing matched V9 localization pilot: {output}")
        return

    training = {row["image"]: row for row in read_json(manifest) if row["split"] == "train"}
    originals = {item["image"]: item for line in source_annotation.read_text(encoding="utf-8").splitlines()
                 if line for item in (json.loads(line),)}
    if originals.keys() != training.keys():
        raise ValueError("V9 train annotation and split manifest contain different images")
    candidates = {}
    for name, item in training.items():
        if any(box[0] == 1 for box in item["boxes"]):
            with Image.open(data_file(data, name)) as image:
                crop = crop_for_boxes(item["boxes"], *image.size)
            if crop:
                candidates[name] = crop
    rng = random.Random(SEED)
    specific = set(rng.sample(sorted(candidates), PAIRS))
    shared = rng.sample(sorted(training.keys() - specific), PAIRS)
    order = sorted(specific) + shared
    rng.shuffle(order)
    counts = {}
    with TemporaryDirectory(dir=output.parent, prefix=".hwd-pilot-") as temp:
        stage = Path(temp) / "prepared"
        (stage / "crops").mkdir(parents=True)
        by_arm = {arm: [] for arm in ARMS}
        pairs = []
        for name in order:
            path = data_file(data, name)
            original_record = {**originals[name], "image": str(path)}
            crop_record = original_record
            match = {"source": name, "group": training[name]["group"], "crop": None}
            if name in specific:
                bounds, boxes = candidates[name]
                relative = Path("crops") / (Path(name).stem + ".png")
                with Image.open(path) as source, source.convert("RGB") as image, image.crop(bounds) as patch:
                    patch.save(stage / relative)
                crop_record = make_record(SimpleNamespace(image=str(output / relative), size=(CROP, CROP)), boxes)
                match["crop"] = {"bounds": bounds, "boxes": boxes, "file": relative.as_posix()}
            by_arm[ARMS[0]].append(original_record)
            by_arm[ARMS[1]].append(crop_record)
            pairs.append(match)

        for arm, rows in by_arm.items():
            annotation = Path(arm) / "train.jsonl"
            (stage / arm).mkdir()
            with (stage / annotation).open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            # Keep distinct recipe paths while pointing at the same split root.
            recipe = {"hwd_loc_pilot": {"annotation": str(output / annotation), "root": str(data),
                                       "repeat_time": 1.0, "data_augment": False, "visual_prompt": False}}
            dump(stage / arm / "train_recipe.json", recipe)
            counts[arm] = {"train": {"rows": len(rows), "sha256": checksum(stage / annotation, "sha256")}}
        dump(stage / "matched_views.json", pairs)
        dump(stage / "summary.json", {"signature": signature, "recipes": counts, "eligible": len(candidates),
                                     "common_whole_images": PAIRS, "replaced_views": PAIRS})
        stage.rename(output)
    print(f"{len(candidates)} eligible training images; {PAIRS} changed views and {PAIRS} shared per arm.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    folder = REPO / "datasets/v9"
    prepare(folder / "hwd_811", folder / "hwd_loc_pilot", REPO / "runs/vlm/locany_hwd_v9")


if __name__ == "__main__":
    main()
