"""Inspect the released Hybrid Weld Defect ZIP before preparing V9 data."""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageDraw


CLASSES = ("surface", "structural", "geometric")
COLORS = ("#f37c24", "#23c6e0", "#9bd52d")
SOURCE_MD5 = "d4e73d756ded289ef5bf72004d27b1b7"
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_ALIASES = {
    PurePosixPath("HWDD/val/labels/structural10287 (2).txt"):
        PurePosixPath("HWDD/val/labels/structural 10287 (2).txt"),
}


def parse_label(text: str, path: PurePosixPath) -> tuple[tuple, int, list[int]]:
    boxes = []
    border_crossings = 0
    degenerate_lines = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            category_text, *values = line.split()
            category = int(category_text)
            cx, cy, width, height = map(float, values)
            if (category not in range(len(CLASSES)) or
                    not all(isfinite(value) and 0 <= value <= 1 for value in (cx, cy, width, height))):
                raise ValueError("invalid class ID or normalized coordinates")
            if width == 0 or height == 0:
                degenerate_lines.append(number)
                continue
            x1, y1 = cx - width / 2, cy - height / 2
            x2, y2 = cx + width / 2, cy + height / 2
            if not (min(x1, y1) >= -1e-6 and max(x2, y2) <= 1 + 1e-6):
                border_crossings += 1
            boxes.append((category, max(0., x1), max(0., y1), min(1., x2), min(1., y2)))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return tuple(sorted(boxes)), border_crossings, degenerate_lines


def audit(archive: ZipFile) -> tuple[dict, dict]:
    files = {PurePosixPath(info.filename): info for info in archive.infolist() if not info.is_dir()}
    if len(files) != sum(not info.is_dir() for info in archive.infolist()):
        raise ValueError("Repeated archive member names")
    stats = {split: Counter() for split in SPLITS}
    sample = defaultdict(list)
    hashes = defaultdict(list)
    families = defaultdict(list)
    label_paths = set()
    degenerate_labels = {}
    label_aliases_used = {}
    roots = set()
    for path in sorted(files):
        if (path.suffix.lower() not in EXTENSIONS or path.parent.name != "images"
                or path.parent.parent.name not in SPLITS):
            continue
        split_path = path.parent.parent
        split = split_path.name
        roots.add(split_path.parent)
        label = split_path / "labels" / path.with_suffix(".txt").name
        if label not in files and label in LABEL_ALIASES:
            label_aliases_used[path.as_posix()] = LABEL_ALIASES[label].as_posix()
            label = LABEL_ALIASES[label]
        if label not in files or label in label_paths:
            raise ValueError(f"Missing or ambiguous label for {path}")
        label_paths.add(label)
        boxes, border_crossings, degenerate_lines = parse_label(
            archive.read(files[label]).decode("utf-8-sig"), label
        )
        if degenerate_lines:
            degenerate_labels[label.as_posix()] = degenerate_lines
        with Image.open(io.BytesIO(archive.read(files[path]))) as original, original.convert("RGB") as rgb:
            digest = sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
        stats[split].update(images=1, boxes=len(boxes), empty_labels=int(not boxes),
                            boxes_crossing_image_border=border_crossings,
                            degenerate_boxes=len(degenerate_lines))
        stats[split].update(CLASSES[item[0]] for item in boxes)
        hashes[digest].append((path.as_posix(), split, boxes))
        stem = re.sub(r" \(\d+\)$", "", path.stem).casefold()
        families[stem].append((path.as_posix(), split))
        if split == "train":
            for category in sorted({item[0] for item in boxes}):
                sample[category].append((files[path], boxes))
    if len(roots) != 1 or any(not stats[split]["images"] for split in SPLITS):
        raise ValueError(f"Unexpected archive layout: {roots}")
    root = next(iter(roots))
    labels = {path for path in files if path.suffix == ".txt"
              and path.parent.name == "labels" and path.parent.parent.parent == root}
    duplicates = [rows for rows in hashes.values() if len(rows) > 1]
    crossed = [rows for rows in duplicates if len({row[1] for row in rows}) > 1]
    family_crossings = [rows for rows in families.values() if len({row[1] for row in rows}) > 1]
    schema_files = [path for path in files if path.parent == root and path.suffix in {".yaml", ".yml"}]
    dataset_config = {path.as_posix(): archive.read(files[path]).decode("utf-8-sig") for path in schema_files}
    report = {
        "dataset": "Hybrid Weld Defect",
        "doi": "10.5281/zenodo.23468201",
        "archive_md5": SOURCE_MD5,
        "class_ids_from_archive_readme": dict(enumerate(CLASSES)),
        "source_config": dataset_config,
        "original_splits": stats,
        "exact_unique_images": len(hashes),
        "duplicate_image_groups": len(duplicates),
        "duplicate_groups_with_different_labels": sum(len({row[2] for row in rows}) > 1 for rows in duplicates),
        "exact_duplicates_across_splits": [[row[0] for row in rows] for rows in crossed],
        "same_stem_across_splits": [[row[0] for row in rows] for rows in family_crossings],
        "label_filename_aliases": label_aliases_used,
        "degenerate_label_lines": degenerate_labels,
        "orphan_labels": sorted(path.as_posix() for path in labels - label_paths),
    }
    return report, sample


def render_preview(archive: ZipFile, sample: dict, output: Path) -> None:
    panel_width, panel_height = 344, 224
    sheet = Image.new("RGB", (3 * panel_width, 3 * panel_height), "#161d26")
    for row, category in enumerate(range(len(CLASSES))):
        frames = sample[category]
        for column, index in enumerate((len(frames) // 4, len(frames) // 2, len(frames) * 3 // 4)):
            info, boxes = frames[index]
            with Image.open(io.BytesIO(archive.read(info))) as original, original.convert("RGB") as image:
                image.thumbnail((panel_width - 10, panel_height - 26), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(image)
                for label, x1, y1, x2, y2 in boxes:
                    pixels = (round(x1 * (image.width - 1)), round(y1 * (image.height - 1)),
                              round(x2 * (image.width - 1)), round(y2 * (image.height - 1)))
                    draw.rectangle(pixels, outline=COLORS[label], width=2)
                x, y = column * panel_width, row * panel_height
                sheet.paste(image, (x + (panel_width - image.width) // 2, y + (panel_height - 24 - image.height) // 2))
                ImageDraw.Draw(sheet).text((x + 10, y + panel_height - 20),
                                          f"{CLASSES[category]} | {PurePosixPath(info.filename).stem}",
                                          fill=COLORS[category])
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != SOURCE_MD5:
            parser.error("The ZIP checksum does not match the Zenodo release")
    with ZipFile(args.archive) as archive:
        report, sample = audit(archive)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        render_preview(archive, sample, args.output / "train_gt_preview.jpg")
    print(json.dumps(report["original_splits"], indent=2))
    print(f"Exact duplicates across splits: {len(report['exact_duplicates_across_splits'])} groups")
    print(f"Same-stem groups across splits: {len(report['same_stem_across_splits'])} groups")
    print(f"Reports saved to {args.output}")


if __name__ == "__main__":
    main()
