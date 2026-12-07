"""Evaluate V9 checkpoints on the fixed HWD test or validation split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image

from audit_v9_hwd import CLASSES, COLORS, LABEL_ALIASES, SOURCE_MD5, parse_label
from prepare_locany_v9_hwd import VARIANTS, checksum, make_record


REPO = Path(__file__).resolve().parents[1]
PALETTE = dict(zip(CLASSES, COLORS))
SEED = 42
IOU = 0.2
GENERATION = dict(generation_mode="slow", temperature=0.7, top_p=0.9,
                  repetition_penalty=1.1, max_new_tokens=512, max_input_tokens=4096)
EMPTY_BOX = re.compile(r"<box>\s*none\s*</box>", re.IGNORECASE)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def data_file(data: Path, name: str) -> Path:
    path = (data / name).resolve()
    if not path.is_relative_to(data) or not path.is_file():
        raise ValueError(f"Missing or invalid HWD file: {name}")
    return path


def load_split(data: Path, summary: dict, split: str) -> dict:
    rows = read_json(data / "split_manifest.json")
    by_image = {row["image"]: row for row in rows}
    groups = {split: {row["group"] for row in rows if row["split"] == split}
              for split in ("train", "val", "test")}
    if len(by_image) != len(rows) or len({row["pixel_sha256"] for row in rows}) != len(rows):
        raise ValueError("HWD manifest has duplicate images")
    if sum(map(len, groups.values())) != len(set().union(*groups.values())):
        raise ValueError("HWD train, validation and test groups overlap")
    targets = {name: row for name, row in by_image.items() if row["split"] == split}
    expected = {"train": 2608, "val": 326, "test": 327}[split]
    if len(targets) != expected or summary["splits"][split]["images"] != expected:
        raise ValueError(f"Expected {expected} locked HWD {split} images, found {len(targets)}")

    archive_path = data.parent / "raw/HWDD.zip"
    if checksum(archive_path) != SOURCE_MD5:
        raise ValueError("The HWD archive does not match the official checksum")
    class_counts = Counter()
    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for name, row in targets.items():
            data_file(data, name)
            path = PurePosixPath(row["original"])
            label = path.parent.parent / "labels" / path.with_suffix(".txt").name
            if str(label) not in names:
                label = LABEL_ALIASES.get(label, label)
            raw, crossings, degenerate = parse_label(archive.read(str(label)).decode("utf-8-sig"), label)
            quantized = sorted(((cls, *(round(coord * 1000) for coord in box)) for cls, *box in raw),
                               key=lambda box: (*box[1:], box[0]))
            if crossings or degenerate or [list(box) for box in quantized] != row["boxes"]:
                raise ValueError(f"GT differs from the HWD split manifest: {name}")
            row["ground_truth"] = [{"class": CLASSES[cls], "box_01": box} for cls, *box in raw]
            class_counts.update(item["class"] for item in row["ground_truth"])
            if split == "train":
                continue
            if set(row["crop_references"]) != set(CLASSES):
                raise ValueError(f"Row lacks a planned class crop: {name}")
            references = [(None, row["boxed_reference"]), *row["crop_references"].items()]
            for category, ref in references:
                source = by_image.get(ref["source"])
                if (source is None or source["split"] != "train" or source["group"] == row["group"]
                        or source["group"] != ref["group"]):
                    raise ValueError(f"Reference for {name} does not come from its recorded training group")
                if category is not None and CLASSES.index(category) not in {box[0] for box in source["boxes"]}:
                    raise ValueError(f"Reference for {name} has no {category} label")
                data_file(data, ref["image"])
    if class_counts != summary["splits"][split]["boxes"]:
        raise ValueError(f"GT class counts differ from the data summary: {class_counts}")
    return targets


def training_export(run: Path, summary: dict, variant: str) -> dict:
    if not (run / "done.txt").is_file():
        raise ValueError(f"Training run is incomplete: {run}")
    if read_json(run / "data_summary.json") != summary:
        raise ValueError(f"Training run used a different HWD dataset: {run}")
    state = read_json(run / "trainer_state.json")
    losses = read_json(run / "loss_summary.json")
    metrics = read_json(run / "train_results.json")
    step = state["global_step"]
    loss = state["best_metric"]
    checkpoint = state["best_model_checkpoint"]
    if (step != summary["recipes"][variant]["train"]["rows"] or losses["global_step"] != step
            or loss is None or not math.isfinite(loss) or losses["best_metric_eval_loss"] != loss
            or not checkpoint or losses["best_model_checkpoint"] != checkpoint):
        raise ValueError(f"Training steps or best validation checkpoint could not be verified: {run}")
    config = read_json(run / "config.json")
    if config.get("use_llm_lora") != 8 or "AutoModel" not in config.get("auto_map", {}):
        raise ValueError(f"Expected the exported rank-8 LocateAnything model: {run}")
    weights = sorted(run.glob("model*.safetensors"))
    if not weights:
        raise ValueError(f"Missing exported model weights: {run}")
    best = Path(checkpoint).name
    print(f"{variant.upper()}: steps={step}, train loss={metrics['train_loss']:.4f}, "
          f"runtime={metrics['train_runtime']:.2f}s, best val loss={loss:.4f} at {best}", flush=True)
    return {"steps": step, "best_checkpoint": best, "best_validation_loss": loss,
            "train_loss": metrics["train_loss"], "train_runtime": metrics["train_runtime"],
            "config_sha256": checksum(run / "config.json", "sha256"),
            "weights": {file.name: [file.stat().st_size, file.stat().st_mtime_ns] for file in weights}}


def query_references(variant: str, row: dict) -> dict:
    if variant == "v9-n":
        return {category: row["crop_references"][category] for category in CLASSES}
    return {"all": row["boxed_reference"] if variant == "v9-g" else None}


def run_predictions(data: Path, test: dict, variant: str, run: Path, export: dict,
                    split_digest: str, output: Path, *, train_selection: str | None = None) -> list[dict]:
    dest = output / variant
    dest.mkdir(parents=True, exist_ok=True)
    record_path = dest / "predictions.jsonl"
    meta_path = dest / "run_metadata.json"
    metadata = {"model": variant.upper(), "export": export, "test_sha256": split_digest,
                "preparation_script_sha256": checksum(REPO / "scripts/prepare_locany_v9_hwd.py", "sha256"),
                "generation": {**GENERATION, "seed": SEED},
                "queries_per_image": len(CLASSES) if variant == "v9-n" else 1}
    if train_selection is not None:
        metadata["train_selection_sha256"] = train_selection
    if meta_path.is_file() and read_json(meta_path) != metadata:
        raise ValueError(f"Existing predictions used different settings: {dest}")
    if record_path.is_file() and not meta_path.is_file():
        raise ValueError(f"Predictions have no provenance: {record_path}")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    rows = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()
            if line] if record_path.is_file() else []
    if len(rows) > len(test):
        raise ValueError(f"Too many predictions: {record_path}")
    for row, name in zip(rows, test):
        if (row["image"] != name or row["model"] != variant.upper()
                or row["ground_truth"] != test[name]["ground_truth"]
                or row["generation"] != metadata["generation"]
                or row["references"] != query_references(variant, test[name])):
            raise ValueError(f"Existing prediction differs from requested test: {name}")
    if len(rows) == len(test):
        print(f"Already complete: {variant.upper()}, {len(rows)} images")
        return rows

    import torch
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from preview_locany_val import parse_predictions, predict

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run the HWD test")
    # Trainer restores the best validation weights before saving this export
    # with the processor, tokenizer and model code required for inference.
    processor = AutoProcessor.from_pretrained(str(run), trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(run), trust_remote_code=True, local_files_only=True)
    model, loading = AutoModel.from_pretrained(
        str(run), trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True,
    )
    adapter = getattr(model.language_model, "peft_config", {}).get("default")
    bad_adapter_keys = [key for field in ("missing_keys", "unexpected_keys")
                        for key in loading.get(field, []) if ".lora_" in key]
    if adapter is None or adapter.r != 8 or bad_adapter_keys or loading.get("mismatched_keys"):
        raise RuntimeError(f"Failed to restore V9 LoRA weights: {bad_adapter_keys or loading}")
    model.to("cuda").eval()
    args = SimpleNamespace(**GENERATION)
    with record_path.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for index, name in enumerate(list(test)[len(rows):], len(rows) + 1):
            item = test[name]
            refs = query_references(variant, item)
            predictions, prompts, answers = [], {}, {}
            rejected = 0
            with Image.open(data / name) as source, source.convert("RGB") as image:
                for category, ref in refs.items():
                    ref_path = ref["image"] if ref is not None else None
                    prompt = make_record(SimpleNamespace(image=name, size=image.size), (),
                                         class_name=None if category == "all" else category,
                                         reference=ref_path)["conversations"][0]["value"]
                    torch.manual_seed(SEED)
                    torch.cuda.manual_seed_all(SEED)
                    if ref_path is not None:
                        with Image.open(data / ref_path) as sample, sample.convert("RGB") as example:
                            answer = predict(model, processor, tokenizer, image, args, prompt, example)
                    else:
                        answer = predict(model, processor, tokenizer, image, args, prompt)
                    boxes, invalid = parse_predictions(answer, classes=CLASSES)
                    rejected += invalid + max(0, answer.count("<box>") - len(boxes)
                                              - invalid - len(EMPTY_BOX.findall(answer)))
                    predictions.extend(boxes)
                    prompts[category], answers[category] = prompt, answer
            row = {"image": name, "model": variant.upper(), "ground_truth": item["ground_truth"],
                   "predictions": predictions, "rejected_parsed_boxes": rejected, "references": refs,
                   "generation": metadata["generation"], "prompt": prompts, "answer": answers}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            if index % 10 == 0 or index == len(test):
                print(f"{variant.upper()} {index}/{len(test)}: {len(predictions)} boxes, {rejected} rejected", flush=True)
    del model
    torch.cuda.empty_cache()
    return rows


def summarize(data: Path, test: dict, results: dict, output: Path,
              prediction_files: list[Path]) -> None:
    from preview_locany_val import draw_panel

    command = [sys.executable, "-X", "utf8", str(REPO / "scripts/evaluate_locany_predictions.py"),
               *map(str, prediction_files),
               "--iou", str(IOU), "--precision-recall-only", "--classes", *CLASSES,
               "--output", str(output / "scores.csv")]
    report = subprocess.check_output(command, text=True, encoding="utf-8")
    print(report, end="")
    counts = []
    for variant, rows in results.items():
        entry = {"model": variant.upper(), "images": len(rows),
                 "queries": sum(len(row["answer"]) for row in rows),
                 "predicted_boxes": sum(len(row["predictions"]) for row in rows),
                 "rejected_boxes": sum(row["rejected_parsed_boxes"] for row in rows)}
        counts.append(entry)
        line = (f"{entry['model']}: input images={entry['images']}, queries={entry['queries']}, "
                f"predicted boxes={entry['predicted_boxes']}, rejected boxes={entry['rejected_boxes']}")
        print(line)
        report += line + "\n"
    (output / "scores.txt").write_text(report, encoding="utf-8")
    with (output / "counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=counts[0].keys())
        writer.writeheader()
        writer.writerows(counts)

    compare = output / "compare"
    compare.mkdir(exist_ok=True)
    by_image = {variant: {row["image"]: row["predictions"] for row in rows}
                for variant, rows in results.items()}
    for name in sorted(random.Random(SEED).sample(list(test), 8)):
        boxes = [("GT", test[name]["ground_truth"]),
                 *((variant.upper(), by_image[variant][name]) for variant in results)]
        with Image.open(data / name) as source, source.convert("RGB") as image:
            width, height = image.size
            with Image.new("RGB", (width * len(boxes), height)) as panel:
                for index, (title, entries) in enumerate(boxes):
                    with draw_panel(image, entries, f"{title}: {len(entries)}", colors=PALETTE) as column:
                        panel.paste(column, (width * index, 0))
                panel.save(compare / f"{Path(name).stem}.jpg", quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/v9/hwd_811")
    parser.add_argument("--runs", type=Path, default=REPO / "runs/vlm")
    parser.add_argument("--output", type=Path, help="Override the default output directory")
    parser.add_argument("--check", action="store_true", help="Check data provenance and model exports without inference")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--diagnose-validation", action="store_true",
                            help="Use only V9 on the 326 validation images and classify errors")
    evaluation.add_argument("--compare-loc-pilot", action="store_true",
                            help="Compare matched V9 localization continuations on validation only")
    evaluation.add_argument("--compare-surface-pilot", action="store_true",
                            help="Compare matched V9 surface-error continuations on validation only")
    args = parser.parse_args()
    compare_pilot = args.compare_loc_pilot or args.compare_surface_pilot
    split = "val" if args.diagnose_validation or compare_pilot else "test"
    data = args.data.resolve()
    summary = read_json(data / "summary.json")
    prior_validation = args.runs / "locany_hwd_v9_val_diagnostics"
    output_name = "locany_hwd_test"
    summaries = {variant: summary for variant in VARIANTS}
    if args.diagnose_validation:
        output_name = prior_validation.name
        summaries = {"v9": summary}
    if args.compare_loc_pilot:
        output_name = "locany_hwd_v9_loc_pilot_val"
        pilot = read_json(data.parent / "hwd_loc_pilot/summary.json")
        summaries = {"v9": summary, "v9-loc-control": pilot, "v9-loc-crop": pilot}
    if args.compare_surface_pilot:
        from prepare_locany_v9_surface_pilot import ARMS

        output_name = "locany_hwd_v9_surface_pilot_val"
        pilot = read_json(data.parent / "hwd_surface_pilot/summary.json")
        summaries = {"v9": summary, **dict.fromkeys(ARMS, pilot)}
    if compare_pilot:
        if pilot["signature"]["split_sha256"] != checksum(data / "split_manifest.json", "sha256"):
            raise ValueError("The pilot used a different HWD split")
    output = (args.output or (args.runs / output_name)).resolve()
    signature = summary["signature"]
    if (tuple(summary["classes"]) != CLASSES
            or signature["archive_md5"] != SOURCE_MD5
            or signature["script_sha256"] != checksum(REPO / "scripts/prepare_locany_v9_hwd.py", "sha256")):
        raise ValueError("Dataset does not match the locked HWD preparation and classes")
    targets = load_split(data, summary, split)
    runs = {variant: args.runs / f"locany_hwd_{variant}" for variant in summaries}
    exports = {variant: training_export(run, summaries[variant], variant) for variant, run in runs.items()}
    if compare_pilot and pilot["signature"]["base_export"] != exports["v9"]:
        raise ValueError("The V9 export differs from the pilot starting weights")
    print(f"HWD {split}: {len(targets)} images, "
          f"{sum(len(row['ground_truth']) for row in targets.values())} original GT boxes")
    if args.check:
        return
    digest = checksum(data / "split_manifest.json", "sha256")
    destinations = {variant: prior_validation if compare_pilot and variant == "v9" else output
                    for variant in summaries}
    results = {variant: run_predictions(data, targets, variant, runs[variant], exports[variant], digest, dest)
               for variant, dest in destinations.items()}
    if args.diagnose_validation:
        from diagnose_locany_hwd import diagnose

        diagnose(results["v9"], data, output, IOU)
    else:
        summarize(data, targets, results, output,
                  [dest / variant / "predictions.jsonl" for variant, dest in destinations.items()])
        if compare_pilot:
            from diagnose_locany_hwd import diagnose

            for variant in (name for name in results if name != "v9"):
                diagnose(results[variant], data, output / variant, IOU)


if __name__ == "__main__":
    main()
