"""Download and prepare the released HWD dataset for the V9 experiment."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageOps

from audit_v9_hwd import CLASSES, COLORS, EXTENSIONS, LABEL_ALIASES, SOURCE_MD5, SPLITS, parse_label


REPO = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://zenodo.org/records/23468201/files/HWDD.zip?download=1"
SOURCE_BYTES = 506_915_860
VARIANTS = ("v9", "v9-g", "v9-n")
RATIOS = (0.8, 0.1, 0.1)
EMPTY = "<box>none</box>"
BACKGROUND = (
    "This is a photograph of a weld. Find distinct visible instances and draw tight boxes. "
    "Surface defects include spatter, arc marks, and scratches around the seam. "
    "Structural defects include cracks, pores, burn-through, and missing weld segments. "
    "Geometric defects include undercut, overlap, excess metal, and irregular bead profiles. "
    "Use the category labels surface, structural, and geometric. Return only the detections "
    "as class tags and box tokens on the normalized 0–1000 grid, ordered by the left "
    "coordinate and then the top coordinate. If no requested defect is visible, return "
    f"{EMPTY}. Avoid duplicates and whole-image boxes for localized defects."
)


@dataclass(frozen=True)
class Sample:
    path: PurePosixPath
    size: tuple[int, int]
    digest: str
    perceptual_hash: int
    raw_boxes: tuple
    boxes: tuple[tuple[int, int, int, int, int], ...]
    invalid: bool

    @property
    def image(self) -> str:
        stable_name = sha256(str(self.path).encode()).hexdigest()[:20]
        return f"images/{stable_name}{self.path.suffix.lower()}"


def checksum(path: Path, algorithm: str = "md5") -> str:
    with path.open("rb") as handle:
        return file_digest(handle, algorithm).hexdigest()


def download(archive: Path) -> None:
    if archive.exists():
        if checksum(archive) != SOURCE_MD5:
            raise ValueError(f"Existing archive has the wrong MD5: {archive}")
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".zip.part")
    for attempt in range(1, 5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == SOURCE_BYTES and checksum(partial) == SOURCE_MD5:
                partial.replace(archive)
                return
            if offset >= SOURCE_BYTES:
                partial.unlink()
                offset = 0
            headers = {"User-Agent": "weldguard-hwd/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = Request(SOURCE_URL, headers=headers)
            print(f"Downloading HWD from Zenodo (attempt {attempt}, offset {offset:,} bytes)", flush=True)
            with urlopen(request, timeout=90) as response:
                range_header = response.headers.get("Content-Range", "")
                resume = offset and response.status == 206 and range_header.startswith(f"bytes {offset}-")
                if response.status == 206 and not resume:
                    raise OSError(f"Unexpected download range: {range_header}")
                with partial.open("ab" if resume else "wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            if checksum(partial) == SOURCE_MD5:
                partial.replace(archive)
                return
            if partial.stat().st_size >= SOURCE_BYTES:
                partial.unlink()
            raise OSError("Zenodo archive download is incomplete or does not match the published MD5")
        except (OSError, HTTPException) as error:
            if attempt == 4:
                raise
            if isinstance(error, HTTPError) and error.code == 416 and partial.exists():
                partial.unlink()
            time.sleep(attempt * 2)


def difference_hash(image: Image.Image) -> int:
    gray = ImageOps.grayscale(image)
    horizontal = gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    vertical = gray.resize((8, 9), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for row in range(8):
        for col in range(8):
            left = row * 9 + col
            top = row * 8 + col
            bits = (bits << 2) | (2 * (horizontal[left] > horizontal[left + 1])) | (vertical[top] > vertical[top + 8])
    return bits


def inspect(archive: ZipFile) -> list[Sample]:
    members = set(archive.namelist())
    samples = []
    for name in sorted(members):
        path = PurePosixPath(name)
        if (len(path.parts) != 4 or path.parts[0] != "HWDD" or path.parts[1] not in SPLITS
                or path.parts[2] != "images" or path.suffix.lower() not in EXTENSIONS):
            continue
        if ":" in path.name or "\\" in path.name:
            raise ValueError(f"Unexpected archive image path: {name}")
        label = path.parent.parent / "labels" / path.with_suffix(".txt").name
        if label.as_posix() not in members:
            label = LABEL_ALIASES.get(label, label)
        raw_boxes, crossings, degenerate = parse_label(archive.read(str(label)).decode("utf-8-sig"), label)
        boxes = tuple(sorted(((cls, *(round(coord * 1000) for coord in box)) for cls, *box in raw_boxes),
                             key=lambda box: (*box[1:], box[0])))
        invalid = bool(crossings or degenerate or any(x1 >= x2 or y1 >= y2 for _, x1, y1, x2, y2 in boxes))
        with Image.open(io.BytesIO(archive.read(name))) as original, original.convert("RGB") as image:
            digest = sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
            samples.append(Sample(path, image.size, digest, difference_hash(image), raw_boxes, boxes, invalid))
    if len(samples) != 3510 or len({sample.image.casefold() for sample in samples}) != len(samples):
        raise ValueError("Unexpected image count or ambiguous extracted image names")
    return samples


def group_samples(samples: list[Sample]) -> tuple[list[list[Sample]], dict[str, str]]:
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(first: int, second: int) -> None:
        parents[root(second)] = root(first)

    stems, digests = {}, defaultdict(list)
    aspects = [sample.size[0] / sample.size[1] for sample in samples]
    for index, sample in enumerate(samples):
        stem = re.sub(r"\s*\(\d+\)$", "", sample.path.stem).casefold()
        join(stems.setdefault(stem, index), index)
        if digests[sample.digest]:
            join(digests[sample.digest][0], index)
        digests[sample.digest].append(index)
        for other_index, other in enumerate(samples[:index]):
            if (abs(aspects[index] / aspects[other_index] - 1) <= 0.08
                    and (sample.perceptual_hash ^ other.perceptual_hash).bit_count() <= 6):
                join(other_index, index)

    excluded = {}
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        copies = digests[sample.digest]
        if any(samples[copy].raw_boxes != sample.raw_boxes for copy in copies):
            reason = "conflicting_exact_duplicate"
        elif sample.invalid:
            reason = "invalid_label"
        elif not sample.boxes:
            reason = "empty_labels_unverified"
        elif index != copies[0]:
            reason = "identical_image_and_labels"
        else:
            groups[root(index)].append(sample)
            continue
        excluded[str(sample.path)] = reason
    return list(groups.values()), excluded


def assign_splits(groups: list[list[Sample]], rng: random.Random) -> dict[str, list[tuple[str, Sample]]]:
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    counts = {split: Counter() for split in SPLITS}
    assigned = {split: [] for split in SPLITS}
    statistics = []
    total = Counter()
    for group in groups:
        stats = Counter(images=len(group))
        for sample in group:
            stats.update({cls for cls, *_ in sample.boxes})
        total.update(stats)
        statistics.append(stats)
    targets = {split: {key: count * ratio for key, count in total.items()}
               for split, ratio in zip(SPLITS, RATIOS)}
    for group, stats in zip(groups, statistics):
        def change(split: str) -> float:
            return sum(((counts[split][key] + delta - target) ** 2 - (counts[split][key] - target) ** 2)
                       / target * (3 if key == "images" else 1)
                       for key, delta in stats.items() if (target := targets[split][key]) > 0)

        split = min(SPLITS, key=change)
        group_id = str(group[0].path)
        assigned[split].extend((group_id, sample) for sample in group)
        counts[split].update(stats)
    for split, items in assigned.items():
        if {cls for _, sample in items for cls, *_ in sample.boxes} != set(range(len(CLASSES))):
            raise ValueError(f"Grouped split {split} does not include all classes")
        rng.shuffle(items)
    return assigned


def answer(boxes: tuple) -> str:
    return "".join(f"<ref>{CLASSES[cls]}</ref><box><{x1}><{y1}><{x2}><{y2}></box>"
                   for cls, x1, y1, x2, y2 in boxes) or EMPTY


def make_record(sample: Sample, boxes: tuple, class_name: str | None = None,
                reference: str | None = None) -> dict:
    if class_name is None:
        prompt = "<image-1> Locate all the instances that matches the following description: " + "</c>".join(CLASSES) + "."
        if reference is not None:
            prompt += "\n<image-2> This second photograph shows labeled examples. Detect defects in the first photograph only."
    else:
        query = "<image-2>" if reference is not None else class_name
        prompt = f"<image-1> Detect all the objects in the image that belong to the category set: {query}."
    width, height = sample.size
    prompt += f"\n\n{BACKGROUND}\nTarget image size: {width} × {height} pixels."
    media = {"image": sample.image} if reference is None else {"image_list": [sample.image, reference]}
    return {**media, "conversations": [{"from": "human", "value": prompt},
                                      {"from": "gpt", "value": answer(boxes)}]}


def image_box(box: tuple, size: tuple[int, int]) -> tuple[int, int, int, int]:
    _, x1, y1, x2, y2 = box
    width, height = size
    return x1 * width // 1000, y1 * height // 1000, (x2 * width + 999) // 1000, (y2 * height + 999) // 1000


def references(train: list[tuple[str, Sample]], directory: Path) -> tuple[dict, dict]:
    boxed, crops = {}, defaultdict(list)
    (directory / "references").mkdir()
    for index, (group, sample) in enumerate(train):
        with Image.open(directory / sample.image) as source, source.convert("RGB") as image:
            first = {}
            for box in sample.boxes:
                first.setdefault(box[0], box)
            for cls, box in first.items():
                path = f"references/crop_{index:05d}_{cls}.jpg"
                with image.crop(image_box(box, image.size)) as crop:
                    crop.save(directory / path, quality=95)
                crops[cls].append({"image": path, "source": sample.image, "group": group})
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(image)
            for box in sample.boxes:
                coordinates = image_box(box, image.size)
                shade = COLORS[box[0]]
                draw.rectangle(coordinates, outline=shade, width=2)
                draw.text((coordinates[0], max(0, coordinates[1] - 12)), CLASSES[box[0]],
                          fill=shade, stroke_width=1, stroke_fill="black")
            path = f"references/boxed_{index:05d}.jpg"
            image.save(directory / path, quality=95)
            boxed[sample.image] = {"image": path, "source": sample.image, "group": group}
    return boxed, crops


def dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_inputs(directory: Path, final: Path, assigned: dict, rng: random.Random) -> dict:
    boxed, crops = references(assigned["train"], directory)
    counts = {}
    plans = []
    for split, items in assigned.items():
        for group, sample in items:
            valid = [ref for ref in boxed.values() if ref["group"] != group]
            ref = rng.choice(valid)
            class_crops = {CLASSES[cls]: rng.choice(bank) for cls, bank in crops.items()} if split != "train" else {}
            plans.append({"image": sample.image, "group": group, "split": split, "pixel_sha256": sample.digest,
                          "original": str(sample.path), "boxes": sample.boxes, "boxed_reference": ref,
                          "crop_references": class_crops})
    dump(directory / "split_manifest.json", plans)
    by_image = {row["image"]: row for row in plans}
    for variant in VARIANTS:
        (directory / variant).mkdir()
        counts[variant] = {}
        for split in ("train", "val"):
            rows = []
            positives = negatives = 0
            for _, sample in assigned[split]:
                plan = by_image[sample.image]
                if variant == "v9":
                    rows.append(make_record(sample, sample.boxes))
                elif variant == "v9-g":
                    rows.append(make_record(sample, sample.boxes, reference=plan["boxed_reference"]["image"]))
                else:
                    for cls, name in enumerate(CLASSES):
                        boxes = tuple(box for box in sample.boxes if box[0] == cls)
                        positives += bool(boxes)
                        negatives += not boxes
                        ref = plan["crop_references"][name]["image"] if split == "val" else None
                        rows.append(make_record(sample, boxes, class_name=name, reference=ref))
            annotation = Path(variant) / f"{split}.jsonl"
            with (directory / annotation).open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            recipe = {f"{variant}_{split}": {"annotation": str(final / annotation), "root": str(final),
                      "repeat_time": 1.0, "data_augment": False, "visual_prompt": variant == "v9-n" and split == "train"}}
            dump(directory / variant / f"{split}_recipe.json", recipe)
            counts[variant][split] = {"rows": len(rows), "positive_class_queries": positives,
                                     "negative_class_queries": negatives, "sha256": checksum(directory / annotation, "sha256")}
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPO / "datasets/v9/raw/HWDD.zip")
    parser.add_argument("--output", type=Path, default=REPO / "datasets/v9/hwd_811")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output.resolve()
    signature = {"archive_md5": SOURCE_MD5, "seed": args.seed, "script_sha256": checksum(Path(__file__), "sha256"),
                 "label_parser_sha256": checksum(Path(__file__).with_name("audit_v9_hwd.py"), "sha256")}
    download(args.archive)
    if output.exists():
        metadata = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if metadata["signature"] != signature:
            parser.error(f"Different preparation settings in {output}. Choose a new --output path.")
        print(json.dumps(metadata, indent=2))
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    with ZipFile(args.archive) as archive, TemporaryDirectory(dir=output.parent, prefix=".hwd-v9-") as scratch:
        directory = Path(scratch) / "prepared"
        directory.mkdir()
        samples = inspect(archive)
        groups, excluded = group_samples(samples)
        assigned = assign_splits(groups, rng)
        for items in assigned.values():
            for _, sample in items:
                path = directory / sample.image
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(str(sample.path)))
        summary = {"signature": signature, "source": SOURCE_URL, "classes": CLASSES,
                   "excluded": dict(Counter(excluded.values())), "splits": {}}
        for split, items in assigned.items():
            box_count = Counter(CLASSES[cls] for _, sample in items for cls, *_ in sample.boxes)
            summary["splits"][split] = {"images": len(items), "groups": len({group for group, _ in items}),
                                        "boxes": dict(box_count)}
        summary["recipes"] = write_inputs(directory, output, assigned, rng)
        dump(directory / "excluded.json", excluded)
        dump(directory / "summary.json", summary)
        directory.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
