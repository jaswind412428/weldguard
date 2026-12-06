"""Explain class-aware HWD validation misses and false positives."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from audit_v9_hwd import CLASSES, COLORS
from evaluate_locany_predictions import iou, match_boxes, scores


MISS_REASONS = ("wrong_class", "shared_box", "low_overlap", "no_overlap")
FP_REASONS = ("wrong_class", "same_class_overlap", "other_class_overlap", "low_overlap", "no_overlap")


def classify_errors(truth: list[dict], predictions: list[dict], threshold: float) -> tuple[list, list, list]:
    correct = match_boxes(truth, predictions, threshold)
    used = set(correct.values())
    missed = [index for index in range(len(truth)) if index not in correct]
    extra = [index for index in range(len(predictions)) if index not in used]
    cross = match_boxes([truth[index] for index in missed], [predictions[index] for index in extra],
                        threshold, ignore_class=True)
    wrong_classes = {missed[left]: extra[right] for left, right in cross.items()}
    wrong_predictions = {right: left for left, right in wrong_classes.items()}

    def closest(box: dict, candidates: list[dict], paired_index: int | None) -> tuple[dict | None, float]:
        if paired_index is not None:
            other = candidates[paired_index]
            return other, iou(box["box_01"], other["box_01"])
        overlap, index = max(((iou(box["box_01"], other["box_01"]), index)
                              for index, other in enumerate(candidates)), default=(0.0, -1))
        return (candidates[index] if overlap > 0 else None), overlap

    misses = []
    for index in missed:
        gt = truth[index]
        other, overlap = closest(gt, predictions, wrong_classes.get(index))
        if index in wrong_classes:
            reason = "wrong_class"
        elif overlap >= threshold:
            reason = "shared_box"
        else:
            reason = "low_overlap" if overlap > 0 else "no_overlap"
        misses.append((gt, other, overlap, reason))

    false_positives = []
    for index in extra:
        pred = predictions[index]
        other, overlap = closest(pred, truth, wrong_predictions.get(index))
        if index in wrong_predictions:
            reason = "wrong_class"
        elif overlap >= threshold:
            reason = "same_class_overlap" if other["class"] == pred["class"] else "other_class_overlap"
        else:
            reason = "low_overlap" if overlap > 0 else "no_overlap"
        false_positives.append((pred, other, overlap, reason))
    return [truth[index]["class"] for index in correct], misses, false_positives


def diagnose(rows: list[dict], data: Path, output: Path, threshold: float) -> None:
    from preview_locany_val import draw_panel

    true_positives = Counter()
    totals = Counter()
    confusion = Counter()
    fieldnames = ("image", "kind", "class", "reason", "box_01", "other_class", "other_box_01", "pair_iou")
    examples = {reason: [] for reason in MISS_REASONS}
    seen = set()
    with (output / "validation_errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            classes, misses, false_positives = classify_errors(row["ground_truth"], row["predictions"], threshold)
            true_positives.update(classes)
            for kind, errors in (("FN", misses), ("FP", false_positives)):
                for primary, other, overlap, reason in errors:
                    label = primary["class"]
                    totals[kind, label, reason] += 1
                    if kind == "FN" and reason == "wrong_class":
                        confusion[label, other["class"]] += 1
                    if (kind == "FN" and label == "structural" and len(examples[reason]) < 3
                            and row["image"] not in seen):
                        examples[reason].append(row)
                        seen.add(row["image"])
                    writer.writerow({"image": row["image"], "kind": kind, "class": label, "reason": reason,
                                     "box_01": json.dumps(primary["box_01"]),
                                     "other_class": other["class"] if other else "",
                                     "other_box_01": json.dumps(other["box_01"]) if other else "",
                                     "pair_iou": round(overlap, 4)})

    model = rows[0].get("model", "V9")
    lines = [f"{model} validation ({len(rows)} images, class-aware IoU >= {threshold:g})"]
    for cls in CLASSES:
        misses = {key: totals["FN", cls, key] for key in MISS_REASONS}
        false_positives = {key: totals["FP", cls, key] for key in FP_REASONS}
        stats = scores(true_positives[cls], sum(false_positives.values()), sum(misses.values()))
        lines.extend((
            f"{cls}: TP={stats['tp']} FP={stats['fp']} FN={stats['fn']} "
            f"P={stats['precision']:.3f} R={stats['recall']:.3f}",
            "  FN " + ", ".join(f"{key}={count}" for key, count in misses.items()),
            "  FP " + ", ".join(f"{key}={count}" for key, count in false_positives.items()),
        ))
    lines.append("Wrong-class pairs (GT -> predicted)")
    lines.extend(f"  {gt} -> {pred}: {count}" for (gt, pred), count in sorted(confusion.items()))
    summary = "\n".join(lines) + "\n"
    (output / "diagnosis.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")

    compare = output / "compare_structural"
    compare.mkdir(exist_ok=True)
    colors = dict(zip(CLASSES, COLORS))
    for reason, cases in examples.items():
        for row in cases:
            name = row["image"]
            with Image.open(data / name) as source, source.convert("RGB") as image:
                with Image.new("RGB", (2 * image.width, image.height)) as canvas:
                    with draw_panel(image, row["ground_truth"], "GT", colors=colors) as gt:
                        canvas.paste(gt, (0, 0))
                    with draw_panel(image, row["predictions"], f"{model} | {reason}", colors=colors) as pred:
                        canvas.paste(pred, (image.width, 0))
                    canvas.save(compare / f"{reason}_{Path(name).stem}.jpg", quality=90)
