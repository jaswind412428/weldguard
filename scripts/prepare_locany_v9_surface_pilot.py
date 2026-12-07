"""Mine, review and sample confirmed HWD surface false positives for V9 continuation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps

from audit_locany_hwd_surface import draw_panel, nonoverlapping_surface
from audit_v9_hwd import CLASSES
from evaluate_locany_predictions import iou
from evaluate_locany_v9_hwd import REPO, SEED, data_file, load_split, read_json, run_predictions, training_export
from prepare_locany_v9_hwd import checksum, dump


ARMS = ("v9-surface-control", "v9-surface-2x")
MINE_IMAGES = 500
REVIEW_CASES = 120
EXTENDED_REVIEW_CASES = 180
MIN_APPROVED = 20
MAX_APPROVED = 60
STEPS = 600
REVIEW_FIELDS = ("case", "image", "decision", "notes")
DECISIONS = {"", "negative", "possible_defect", "uncertain"}


def select_cases(rows: list[dict], training: dict, prior: list[dict] | None = None) -> list[dict]:
    rng = random.Random(SEED)
    order = list(rows)
    rng.shuffle(order)
    cases = list(prior or [])
    groups = {training[case["image"]]["group"] for case in cases}
    limit = EXTENDED_REVIEW_CASES if prior is not None else REVIEW_CASES
    for row in order:
        name = row["image"]
        group = training[name]["group"]
        boxes = nonoverlapping_surface(row["predictions"], row["ground_truth"])
        if not boxes or group in groups:
            continue
        groups.add(group)
        cases.append({"case": len(cases) + 1, "image": name, "box_01": rng.choice(boxes)["box_01"]})
        if len(cases) == limit:
            break
    return cases


def mine(data: Path, base: Path, mining: Path, review: Path, *, extend: bool = False) -> None:
    manifest = data / "split_manifest.json"
    digest = checksum(manifest, "sha256")
    summary = read_json(data / "summary.json")
    export = training_export(base, summary, "v9")
    training = load_split(data, summary, "train")
    selection = random.Random(SEED).sample(sorted(training), MINE_IMAGES)
    selection_digest = sha256("\n".join(selection).encode("utf-8")).hexdigest()
    rows = run_predictions(data, {name: training[name] for name in selection}, "v9", base, export,
                           digest, mining, train_selection=selection_digest)
    cases = select_cases(rows, training)
    review.mkdir(parents=True, exist_ok=True)
    candidate_path = review / "candidates.json"
    candidate_data = {"split_sha256": digest, "selection_sha256": selection_digest,
                      "mined_images": len(selection), "cases": cases}
    first_batch = candidate_data
    if extend:
        groups = {training[case["image"]]["group"] for case in cases}
        remaining = [name for name in sorted(training.keys() - set(selection))
                     if training[name]["group"] not in groups]
        remaining_digest = sha256("\n".join(remaining).encode("utf-8")).hexdigest()
        rows = run_predictions(data, {name: training[name] for name in remaining}, "v9", base, export, digest,
                               mining.with_name(mining.name + "_more"), train_selection=remaining_digest)
        candidate_data = {"split_sha256": digest, "selection_sha256": remaining_digest,
                          "initial_selection_sha256": selection_digest,
                          "mined_images": len(selection) + len(remaining),
                          "cases": select_cases(rows, training, cases)}
    if candidate_path.exists():
        previous = read_json(candidate_path)
        if extend and previous == first_batch:
            temporary = candidate_path.with_suffix(".tmp")
            dump(temporary, candidate_data)
            temporary.replace(candidate_path)
        elif previous != candidate_data:
            raise ValueError(f"Existing review covers a different selection: {candidate_path}")
    else:
        dump(candidate_path, candidate_data)
    print(f"Selected {len(candidate_data['cases'])} training-only surface candidates from "
          f"{candidate_data['mined_images']} images.")


def read_cases(data: Path, review: Path, training: dict) -> dict:
    candidates = read_json(review / "candidates.json")
    manifest = data / "split_manifest.json"
    # A local Windows export can differ from the GPU manifest only in line endings.
    normalized_digest = sha256(manifest.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if candidates["split_sha256"] not in (checksum(manifest, "sha256"), normalized_digest):
        raise ValueError("The candidates use a different HWD split")
    cases = candidates["cases"]
    groups = set()
    for index, case in enumerate(cases, 1):
        name = case["image"]
        box = case["box_01"]
        if case["case"] != index or name not in training or training[name]["group"] in groups:
            raise ValueError(f"Invalid or repeated training candidate: {case}")
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError(f"Invalid candidate box: {case}")
        if any(iou(box, gt["box_01"]) > 0 for gt in training[name]["ground_truth"]):
            raise ValueError(f"Candidate overlaps a training annotation: {case}")
        groups.add(training[name]["group"])
    return candidates


def render(data: Path, review: Path) -> None:
    training = load_split(data, read_json(data / "summary.json"), "train")
    candidates = read_cases(data, review, training)
    written = review / "review.csv"
    existing = review_rows(written, candidates, allow_prefix=True) if written.exists() else []
    if not written.exists() or len(existing) != len(candidates["cases"]):
        temporary = written.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows({"case": case["case"], "image": case["image"], "decision": "", "notes": ""}
                             for case in candidates["cases"][len(existing):])
        temporary.replace(written)

    panels = review / "compare"
    panels.mkdir(exist_ok=True)
    for case in candidates["cases"]:
        name = case["image"]
        truth = training[name]["ground_truth"]
        box = case["box_01"]
        with Image.open(data_file(data, name)) as source:
            image = source.convert("RGB")
        width, height = image.size
        a, b, c, d = [round(value * axis) for value, axis in zip(box, (width, height) * 2)]
        margin = max(20, round(max(c - a, d - b) * 0.5))
        bounds = (max(0, a - margin), max(0, b - margin), min(width, c + margin), min(height, d + margin))
        with image, image.crop(bounds) as detail, Image.new("RGB", (1236, 420), "#17202b") as board:
            with draw_panel(image, f"Case {case['case']:03d} | GT", truth) as panel:
                board.paste(panel, (0, 0))
            zoom = ImageOps.contain(detail, (400, 380), Image.Resampling.LANCZOS)
            left, top = (412 - zoom.width) // 2, 30 + (380 - zoom.height) // 2
            board.paste(zoom, (412 + left, top))
            board.paste(zoom, (824 + left, top))
            draw = ImageDraw.Draw(board)
            draw.text((420, 7), "Raw detail", fill="white")
            draw.text((832, 7), "V9 surface candidate", fill="white")
            dx, dy = zoom.width / detail.width, zoom.height / detail.height
            x, y = 824 + left, top
            draw.rectangle((x + round((a - bounds[0]) * dx), y + round((b - bounds[1]) * dy),
                            x + round((c - bounds[0]) * dx), y + round((d - bounds[1]) * dy)),
                           width=3, outline="#ff40d7")
            board.save(panels / f"{case['case']:03d}.jpg", quality=90)
    print(f"Review {len(candidates['cases'])} images in {panels}. Set decision=negative only for confirmed false positives.")


def review_rows(path: Path, candidates: dict, *, allow_prefix: bool = False) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"Unexpected review CSV columns: {path}")
        rows = sorted(reader, key=lambda row: int(row["case"]))
    count = len(candidates["cases"])
    if len(rows) > count or (not allow_prefix and len(rows) != count):
        raise ValueError(f"Review CSV differs from the candidate list: {path}")
    for entry, case in zip(rows, candidates["cases"]):
        if (int(entry["case"]) != case["case"] or entry["image"] != case["image"]
                or entry["decision"].strip() not in DECISIONS):
            raise ValueError(f"Invalid review row for case {case['case']}: {path}")
    return rows


def approved_cases(candidates: dict, path: Path) -> list[str]:
    approved = [row["image"] for row in review_rows(path, candidates) if row["decision"].strip() == "negative"]
    if len(approved) < MIN_APPROVED:
        raise ValueError(f"Confirm at least {MIN_APPROVED} false-positive cases in {path}; found {len(approved)}")
    return approved


def paired_samples(training: dict, approved: list[str]) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(SEED)
    selected = rng.sample(sorted(approved), min(len(approved), MAX_APPROVED))
    background = rng.sample(sorted(training.keys() - set(approved)), STEPS - len(selected))
    control = background + selected
    rng.shuffle(control)
    replace = rng.sample([i for i, name in enumerate(control) if name not in selected], len(selected))
    weighted = control.copy()
    for slot, name in zip(replace, selected, strict=True):
        weighted[slot] = name
    return control, weighted, selected


def prepare(data: Path, base: Path, review: Path, output: Path) -> None:
    summary = read_json(data / "summary.json")
    training = load_split(data, summary, "train")
    candidates = read_cases(data, review, training)
    reviewed = approved_cases(candidates, review / "review.csv")
    control, weighted, selected = paired_samples(training, reviewed)
    base_export = training_export(base, summary, "v9")
    annotation = data / "v9/train.jsonl"
    annotation_digest = checksum(annotation, "sha256")
    if annotation_digest != summary["recipes"]["v9"]["train"]["sha256"]:
        raise ValueError("V9 source training rows differ from the saved data summary")
    source_rows = [json.loads(line) for line in annotation.read_text(encoding="utf-8").splitlines() if line]
    originals = {row["image"]: row for row in source_rows}
    if len(source_rows) != len(originals) or originals.keys() != training.keys():
        raise ValueError("V9 train annotation and split manifest contain different images")

    signature = {"split_sha256": checksum(data / "split_manifest.json", "sha256"),
                 "annotation_sha256": annotation_digest,
                 "builder_sha256": checksum(Path(__file__), "sha256"), "base_export": base_export,
                 "candidates_sha256": checksum(review / "candidates.json", "sha256"),
                 "decisions_sha256": sha256(json.dumps(sorted(reviewed)).encode("utf-8")).hexdigest(),
                 "seed": SEED, "steps": STEPS}
    if output.exists():
        existing = read_json(output / "summary.json")
        if existing["signature"] != signature:
            raise ValueError(f"Existing surface pilot data has a different signature: {output}")
        for arm in ARMS:
            if checksum(output / arm / "train.jsonl", "sha256") != existing["recipes"][arm]["train"]["sha256"]:
                raise ValueError(f"Pilot annotation changed: {arm}")
        print(f"Reusing V9 surface pilot: {output}")
        return

    recipes = {}
    with TemporaryDirectory(dir=output.parent, prefix=".hwd-surface-") as temp:
        stage = Path(temp) / "prepared"
        for arm, order in zip(ARMS, (control, weighted), strict=True):
            relative = Path(arm) / "train.jsonl"
            (stage / arm).mkdir(parents=True)
            with (stage / relative).open("w", encoding="utf-8") as stream:
                for name in order:
                    stream.write(json.dumps(originals[name], ensure_ascii=False) + "\n")
            recipe = {"hwd_surface_pilot": {"annotation": str(output / relative), "root": str(data),
                                          "repeat_time": 1.0, "data_augment": False, "visual_prompt": False}}
            dump(stage / arm / "train_recipe.json", recipe)
            counts = Counter(CLASSES[label] for name in order for label, *_ in training[name]["boxes"])
            recipes[arm] = {"train": {"rows": len(order), "sha256": checksum(stage / relative, "sha256"),
                                      "boxes_by_class": counts,
                                      "approved_exposures": sum(name in selected for name in order)}}
        dump(stage / "matched_rows.json", [{"control": left, "weighted": right}
                                           for left, right in zip(control, weighted, strict=True)])
        dump(stage / "summary.json", {"signature": signature, "recipes": recipes,
                                     "confirmed_candidates": len(reviewed), "repeated_images": len(selected)})
        stage.rename(output)
    print(f"{STEPS} rows per arm; {len(selected)} confirmed images sampled once vs twice.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("mine", "mine-more", "render", "prepare"))
    folder = REPO / "datasets/v9"
    parser.add_argument("--data", type=Path, default=folder / "hwd_811")
    parser.add_argument("--review", type=Path, default=folder / "hwd_surface_train_review")
    parser.add_argument("--runs", type=Path, default=REPO / "runs/vlm")
    args = parser.parse_args()
    data, review, runs = args.data.resolve(), args.review.resolve(), args.runs.resolve()
    base = runs / "locany_hwd_v9"
    if args.action in {"mine", "mine-more"}:
        mine(data, base, runs / "locany_hwd_v9_surface_mine", review, extend=args.action == "mine-more")
    elif args.action == "render":
        render(data, review)
    else:
        prepare(data, base, review, data.parent / "hwd_surface_pilot")


if __name__ == "__main__":
    main()
