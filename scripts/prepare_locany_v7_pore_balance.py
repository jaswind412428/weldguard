"""Build matched V7-control and pore-positive oversampling recipes from train only."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from prepare_locany_v7_family import CLASSES, OUT as V7_DATA, REPO, ROOT, parse_answer, sha


OUT = REPO / "datasets/derived/locany_v7_pore_balance"
VARIANTS = ("v7", "v7-g", "v7-n")
SEED = 42


def read_split(variant: str, split: str, expected_images: int):
    source = V7_DATA / variant
    recipe = json.loads((source / f"{split}_recipe.json").read_text(encoding="utf-8"))
    if len(recipe) != 1:
        raise ValueError(f"Expected one {variant} {split} dataset")
    entry = next(iter(recipe.values()))
    visual = variant == "v7-n"
    if (Path(entry["root"]).resolve() != ROOT.resolve() or entry["repeat_time"] != 1.0
            or entry["data_augment"] or entry["visual_prompt"] is not visual):
        raise ValueError(f"{variant} {split} recipe differs from the original V7 settings")
    annotation = Path(entry["annotation"]).resolve()
    if annotation != (source / f"{split}.jsonl").resolve():
        raise ValueError(f"Unexpected {variant} {split} annotation path: {annotation}")
    rows = [json.loads(line) for line in annotation.read_text(encoding="utf-8").splitlines() if line]
    targets = Counter()
    positives = []
    target_dir = (ROOT / f"fold0/{split}/images").resolve()
    reference_dir = (V7_DATA / "gt_references").resolve()
    for row in rows:
        images = row["image"]
        if variant == "v7-g":
            if not isinstance(images, list) or len(images) != 2:
                raise ValueError("V7-G requires a target and its existing GT reference")
            target, reference = [(ROOT / image).resolve() for image in images]
            if reference.parent != reference_dir or not reference.is_file():
                raise ValueError(f"Invalid V7-G reference: {reference}")
        else:
            target = (ROOT / images).resolve()
        if target.parent != target_dir or not target.is_file():
            raise ValueError(f"Invalid {variant} {split} target: {target}")
        prompt, answer = (message["value"] for message in row["conversations"])
        if visual:
            category = prompt.partition("category set: ")[2].partition(".")[0]
            if category not in CLASSES:
                raise ValueError(f"Missing class query for {target}")
            targets[target, category] += 1
            if answer == f"<ref>{category}</ref><box>none</box>":
                continue
            boxes = parse_answer(answer)
            if any(name != category for name, _ in boxes):
                raise ValueError(f"Answer does not match the {category} query for {target}")
        else:
            targets[target, None] += 1
            boxes = parse_answer(answer)
        if any(name == "pore" for name, _ in boxes):
            positives.append(row)
    actual_targets = {target for target, _ in targets}
    expected = {(target, category) for target in actual_targets
                for category in (CLASSES if visual else (None,))}
    if len(actual_targets) != expected_images or targets.keys() != expected or set(targets.values()) != {1}:
        raise ValueError(f"Missing or repeated targets in the original {variant} {split} dataset")
    return rows, positives, annotation, entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    variant = parser.parse_args().variant
    train, positives, train_source, entry = read_split(variant, "train", 653)
    val, _, val_source, _ = read_split(variant, "val", 164)
    if not 0 < len(positives) < len(train):
        raise ValueError(f"Expected some pore-positive rows in {variant}")
    for arm, weight in (("control", 1), ("2x", 2)):
        directory = OUT / variant / arm
        directory.mkdir(parents=True, exist_ok=True)
        samples = train + positives * (weight - 1)
        random.Random(SEED).shuffle(samples)
        annotation = directory / "train.jsonl"
        annotation.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples),
                              encoding="utf-8")
        recipe = {f"{variant}_pore_{arm}": {**entry, "annotation": str(annotation.resolve())}}
        (directory / "train_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "variant": variant, "arm": arm, "pore_positive_weight": weight,
            "pore_positive_rows": len(positives) * weight,
            "other_rows": len(train) - len(positives), "train_rows": len(samples),
            "unique_train_images": 653, "validation_rows": len(val),
            "train_split": "fold0/train", "validation_split": "fold0/val", "test_used": False,
            "seed": SEED, "max_steps": len(train),
            "starting_checkpoint": f"runs/vlm/locany_{variant.replace('-', '_')}_p04_xy",
            "source_sha256": sha(train_source), "train_sha256": sha(annotation),
            "validation_sha256": sha(val_source),
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{variant}/{arm}: {manifest['pore_positive_rows']}/{len(samples)} pore-positive rows; "
              f"{len(train)} optimizer steps")


if __name__ == "__main__":
    main()
