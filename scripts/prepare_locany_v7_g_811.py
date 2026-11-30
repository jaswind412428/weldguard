"""Prepare the reproducible 80/10/10 LoHi-WELD high resolution split for V7-G2."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

import prepare_locany_v7_family as v7
from locany_image_example import choose_reference
from prepare_locany_pilot import IMAGE_EXTENSIONS


OUT = v7.REPO / "datasets/derived/locany_v7_g_811"
OLD_SPLITS = {"fold0/train": 653, "fold0/val": 164, "test": 205}
SIZES = {"train": 818, "val": 102, "test": 102}
SPLIT_SEED = 20261130
PROMPT = v7.REPO / "prompts/locany_p04_balanced.txt"
OLD_ANNOTATION = v7.OUT / "v7-g/train.jsonl"
OLD_PREDICTIONS = v7.REPO / "runs/vlm/v7_nine_test/v7-g_gt/predictions.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def text_digest(path: Path) -> str:
    # The data and P04 must hash the same on Windows and Linux checkouts.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def read_source(root: Path) -> dict[str, dict]:
    rows = {}
    names, fingerprints = set(), {}
    for split, count in OLD_SPLITS.items():
        images = sorted(p for p in (root / split / "images").iterdir()
                        if p.suffix.lower() in IMAGE_EXTENSIONS)
        if len(images) != count:
            raise ValueError(f"{split}: found {len(images)} images, expected {count}")
        for path in images:
            image = path.relative_to(root).as_posix()
            label = root / split / "labels" / f"{path.stem}.txt"
            boxes = v7.sorted_boxes([(v7.NAMES[cls], box) for cls, box in v7.read_boxes(label)])
            if not boxes or path.name in names:
                raise ValueError(f"Missing usable GT or repeated basename: {image}")
            names.add(path.name)
            with Image.open(path) as opened, opened.convert("RGB") as rgb:
                fingerprint = hashlib.sha256(repr(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if fingerprint in fingerprints:
                raise ValueError(f"Duplicate image pixels: {image} and {fingerprints[fingerprint]}")
            fingerprints[fingerprint] = image
            rows[image] = {"old_split": split, "boxes": boxes, "pixel_sha256": fingerprint,
                           "label_sha256": text_digest(label)}
    return rows


def stratified_sample(pool: list[str], rows: dict[str, dict], size: int, seed: int) -> list[str]:
    """Use a fixed seed within strata defined by the classes present in each image."""
    strata = defaultdict(list)
    for image in pool:
        signature = tuple(sorted({name for name, _ in rows[image]["boxes"]}))
        strata[signature].append(image)
    if not 0 < size <= len(pool):
        raise ValueError(f"Cannot select {size} from {len(pool)} candidates")
    quotas = {key: len(group) * size // len(pool) for key, group in strata.items()}
    by_remainder = sorted(strata, key=lambda key: (-(len(strata[key]) * size % len(pool)), key))
    for key in by_remainder[:size - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    return sorted(image for key in sorted(strata)
                  for image in rng.sample(sorted(strata[key]), quotas[key]))


def old_reference_order(rows: dict[str, dict], annotation: Path) -> list[dict]:
    train = sorted(path for path, row in rows.items() if row["old_split"] == "fold0/train")
    if annotation.is_file():
        original = [row["image"][0] for row in read_jsonl(annotation)]
        if len(original) != len(train) or set(original) != set(train):
            raise ValueError(f"Historical reference ordering does not match original train: {annotation}")
        train = original
    return [{"source_image": path} for path in train]


def build_manifest(rows: dict[str, dict], reference_order: list[dict]) -> dict:
    # Only the prior test pool is unseen by both the original training and its checkpoint selection.
    pool = [path for path, row in rows.items() if row["old_split"] == "test"]
    test = stratified_sample(pool, rows, SIZES["test"], SPLIT_SEED)
    test_refs = {path: choose_reference(reference_order, path)["source_image"] for path in test}
    excluded = set(test) | set(test_refs.values())
    val = stratified_sample(sorted(rows.keys() - excluded), rows, SIZES["val"], SPLIT_SEED + 1)
    train = sorted(rows.keys() - set(test) - set(val))
    splits = {"train": train, "val": val, "test": test}
    stats = {}
    for split, paths in splits.items():
        counts = Counter(name for path in paths for name, _ in rows[path]["boxes"])
        if len(paths) != SIZES[split] or set(counts) != set(v7.CLASSES):
            raise ValueError(f"Incomplete split: {split}, {len(paths)} images, GT {counts}")
        stats[split] = {
            "images": len(paths),
            "gt_by_class": dict(counts),
            "previous_splits": dict(Counter(rows[path]["old_split"] for path in paths)),
        }
    fingerprints = {path: [data["pixel_sha256"], data["label_sha256"]] for path, data in rows.items()}
    dataset_digest = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "variant": "V7-G2",
        "dataset": "LoHi-WELD high resolution",
        "seed": SPLIT_SEED,
        "prompt": "P04 + image size",
        "prompt_sha256": text_digest(PROMPT),
        "answer_order": "x1, then y1",
        "test_used": False,
        "stats": stats,
        "splits": splits,
        "test_references": test_refs,
        "dataset_sha256": dataset_digest,
    }


def verify_cached_references(manifest: dict) -> None:
    if not OLD_PREDICTIONS.is_file():
        return
    expected = manifest["test_references"]
    for row in read_jsonl(OLD_PREDICTIONS):
        path = f"test/images/{Path(row['image']).name}"
        if path in expected and row["references"]["gt"] != expected[path]:
            raise ValueError(f"Historical reference differs for {path}")


def write_train_data(root: Path, out: Path, rows: dict, manifest: dict) -> None:
    p04 = PROMPT.read_text(encoding="utf-8").strip()
    # Pass roots to the existing V7-G renderer and recipe writer without changes to their behavior.
    v7.ROOT, v7.OUT = root, out
    splits = {split: [{"image": path, "conversations": [
        {"from": "human", "value": p04},
        {"from": "gpt", "value": v7.answer_for(rows[path]["boxes"])},
    ]} for path in manifest["splits"][split]] for split in ("train", "val")}
    refs = [v7.render_reference(row, index) for index, row in enumerate(splits["train"])]
    prepared = {}
    for split, split_rows in splits.items():
        prepared[split] = [v7.with_reference(row, refs, p04)[0] for row in split_rows]
    v7.write_recipe("v7-g", prepared["train"], prepared["val"])
    # The original trainer copies and retains the split manifest alongside the weights.
    (out / "v7-g/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=v7.ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--locked-manifest", type=Path, help="Verify this split before writing recipes")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    rows = read_source(root)
    if not args.manifest_only and not OLD_ANNOTATION.is_file():
        parser.error(f"Missing original V7-G reference order: {OLD_ANNOTATION}")
    manifest = build_manifest(rows, old_reference_order(rows, OLD_ANNOTATION))
    verify_cached_references(manifest)
    if args.locked_manifest and not args.locked_manifest.is_file():
        parser.error(f"Missing locked manifest: {args.locked_manifest}")
    for path in (args.locked_manifest, out / "manifest.json"):
        if path and path.is_file() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Split or input fingerprints changed: {path}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not args.manifest_only:
        write_train_data(root, out, rows, manifest)
    for split, info in manifest["stats"].items():
        print(f"{split}: {info['images']} images, GT={info['gt_by_class']}, "
              f"from previous splits={info['previous_splits']}")
    print(f"Split manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
