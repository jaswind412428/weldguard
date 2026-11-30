"""Run one V7 or V8 weight/input combination on the held-out test or validation split.

The two reference modes use only fold0/train images. Predictions are written
incrementally so rerunning the same command resumes after an interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from locany_image_example import choose_reference as choose_gt_reference
from locany_visual_prompt import CLASSES, choose_reference as choose_crop_reference
from preview_locany_val import draw_panel, ground_truth, parse_predictions, predict


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "datasets/weld-dataset/kfold_high"
SPLIT = ROOT / "test"
MODELS = {
    "v7": REPO / "runs/vlm/locany_v7_p04_xy",
    "v7-g": REPO / "runs/vlm/locany_v7_g_p04_xy",
    "v7-g-811": REPO / "runs/vlm/locany_v7_g_811_p04_xy",
    "v7-g-control": REPO / "runs/vlm/v7_g_pore_balance/control",
    "v7-g-pore2x": REPO / "runs/vlm/v7_g_pore_balance/pore2x",
    "v7-n": REPO / "runs/vlm/locany_v7_n_p04_xy",
    "v8": REPO / "runs/vlm/locany_v8_p10_xy",
    "v8-g": REPO / "runs/vlm/locany_v8_g_p10_xy",
    "v8-n": REPO / "runs/vlm/locany_v8_n_p10_xy",
    "v8-n2-whole": REPO / "runs/vlm/locany_v8_n2_whole_p10",
}
SIZE = " The image is {width} pixels wide and {height} pixels high. Return boxes using the model's normalized 0 to 1000 coordinate scale."
GT_SUFFIX = (
    "\n\nThe second image <image-2> is a different training photograph with its correct defects "
    "already outlined and named. Use it only as a visual example of the four classes. "
    "Locate and classify defects in the first, unmarked image only. Do not copy the "
    "example boxes or their coordinates into the answer."
)
VISUAL_SUFFIX = (
    " Search for the requested visual pattern only. Return boxes for that pattern; "
    "if absent, return the class ref tag followed by <box>none</box>."
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gt_references(family: str) -> list[dict]:
    annotation = REPO / f"datasets/derived/locany_{family}/{family}/train.jsonl"
    folder = REPO / f"datasets/derived/locany_{family}/gt_references"
    rows = [json.loads(line) for line in annotation.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 653:
        raise ValueError(f"Expected 653 train references; got {len(rows)}")
    refs = []
    for index, row in enumerate(rows):
        source = row["image"]
        path = folder / f"train_{index:04d}.jpg"
        if not source.startswith("fold0/train/images/") or not (ROOT / source).is_file() or not path.is_file():
            raise ValueError(f"Invalid train-only GT reference {source}: {path}")
        refs.append({"source_image": source, "image": str(path.resolve())})
    return refs


def load_fixed_gt_reference(manifest: dict) -> dict:
    ref = manifest["fixed_reference"]
    source = (ROOT / ref["source_image"]).resolve()
    rendered = Path(ref["image"]).resolve()
    if (set(ref["classes"]) != set(CLASSES) or
            source.parent != (ROOT / "fold0/train/images").resolve() or
            not source.is_file() or not rendered.is_file() or digest(rendered) != ref["sha256"]):
        raise ValueError("The fixed test example must match the prepared four-class training reference")
    return ref


def load_crop_references() -> list[dict]:
    source = REPO / "datasets/derived/locany_v5_visual/manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("validation_or_test_used_in_training") is not False:
        raise ValueError("Visual reference bank must contain training images only")
    refs = manifest["references"]
    present = {category: 0 for category in CLASSES}
    for ref in refs:
        image = (ROOT / ref["source_image"]).resolve()
        if (ref["class"] not in present or
                not image.is_relative_to(ROOT / "fold0/train/images") or
                not image.is_file() or not Path(ref["image"]).is_file()):
            raise ValueError(f"Invalid train-only crop reference: {ref}")
        present[ref["class"]] += 1
    if any(count == 0 for count in present.values()):
        raise ValueError(f"Missing crop reference class: {present}")
    return refs


def visual_prompt(p04: str, width: int, height: int) -> str:
    paragraphs = p04.split("\n\n")
    if len(paragraphs) != 3 or "pore</c>deposit</c>discontinuity</c>stain" not in paragraphs[0]:
        raise ValueError("P04 changed; review the visual query adaptation")
    return ("<image-1> Detect all the objects in the image that belong to the category set: <image-2>.\n\n"
            + paragraphs[1] + "\n\n" + paragraphs[2] + VISUAL_SUFFIX
            + SIZE.format(width=width, height=height))


def selected_images(split: Path, expected_count: int) -> list[Path]:
    images = sorted(path for path in (split / "images").iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} images in {split}, found {len(images)}")
    for image in images:
        if not (split / "labels" / f"{image.stem}.txt").is_file():
            raise FileNotFoundError(f"Missing label: {split / 'labels' / (image.stem + '.txt')}")
    return images


def previous_records(path: Path, images: list[Path], model_label: str, settings: dict) -> int:
    if not path.is_file():
        return 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) > len(images):
        raise ValueError(f"Too many existing records in {path}")
    for index, row in enumerate(rows):
        if (Path(row["image"]).name != images[index].name or row["model"] != model_label
                or row["generation"] != settings):
            raise ValueError(f"Existing predictions do not match this run at row {index}: {path}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("none", "gt", "visual"), required=True)
    parser.add_argument("--prompt-version", choices=("P04", "P09", "P10"), default="P04")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--resplit-manifest", type=Path,
                        help="Use the fixed V7-G 80/10/10 test subset and its original GT references")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-count", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--generation-mode", choices=("slow", "hybrid", "fast"), default="slow")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    resplit = None
    if args.resplit_manifest:
        if (args.variant not in ("v7-g", "v7-g-811") or args.split != "test" or
                args.mode != "gt" or args.prompt_version != "P04" or args.seed != 42):
            parser.error("The resplit uses V7-G or V7-G2, test, GT, P04 and seed 42")
        resplit = json.loads(args.resplit_manifest.read_text(encoding="utf-8"))
    elif args.variant == "v7-g-811":
        parser.error("V7-G2 requires --resplit-manifest")
    whole_image = args.variant == "v8-n2-whole"
    if whole_image and (args.prompt_version != "P10" or args.mode not in ("none", "gt")):
        parser.error("V8-N2 whole-image evaluation uses P10 with none or gt mode")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    model_path = MODELS[args.variant]
    for name in ("config.json", "done.txt", "loss_summary.json"):
        if not (model_path / name).is_file():
            parser.error(f"Training run is incomplete: missing {model_path / name}")
    split = SPLIT if args.split == "test" else ROOT / "fold0/val"
    images = selected_images(split, 205 if args.split == "test" else 164)
    if resplit is not None:
        targets = set(resplit["splits"]["test"])
        images = [path for path in images if path.relative_to(ROOT).as_posix() in targets]
        if len(targets) != 102 or len(images) != len(targets):
            raise ValueError("Resplit test must contain 102 distinct images from the prior holdout")
        if args.variant == "v7-g-811":
            training_manifest = json.loads((model_path / "data_manifest.json").read_text(encoding="utf-8"))
            if resplit != training_manifest:
                raise ValueError("Training and inference split manifests differ")
    prompt_path = REPO / {
        "P04": "prompts/locany_p04_balanced.txt",
        "P09": "prompts/locany_p09_inference.json",
        "P10": "prompts/locany_p10_task_format_features.json",
    }[args.prompt_version]
    if args.prompt_version == "P04":
        p04 = prompt_path.read_text(encoding="utf-8").strip()
        alternate = None
    else:
        p04 = None
        alternate = json.loads(prompt_path.read_text(encoding="utf-8"))
        if set(alternate) != {"none", "gt", "visual"}:
            parser.error(f"{args.prompt_version} must contain exactly the three inference modes")
        for mode, prompt in alternate.items():
            if (not isinstance(prompt, str) or prompt.count("<image-1>") != 1
                    or prompt.count("<image-2>") != (mode != "none")):
                parser.error(f"Invalid {args.prompt_version} image placeholders for {mode}")
            if args.prompt_version == "P10" and (prompt.count("{width}") != 1 or
                                                  prompt.count("{height}") != 1):
                parser.error(f"P10 must place the image dimensions in {mode}")
    fixed_reference = None
    if whole_image:
        manifest = json.loads((model_path / "data_manifest.json").read_text(encoding="utf-8"))
        if manifest["test_used"] is not False or manifest["prompt_sha256"] != digest(prompt_path):
            raise ValueError("V8-N2 training manifest or P10 prompt does not match the test setup")
        if args.mode == "gt":
            fixed_reference = load_fixed_gt_reference(manifest)
    gt_refs = load_gt_references(args.variant.split("-")[0]) if args.mode == "gt" and not whole_image else None
    if resplit is not None:
        prompt_bytes = prompt_path.read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(prompt_bytes).hexdigest() != resplit["prompt_sha256"]:
            raise ValueError("P04 changed since the resplit was prepared")
        train_paths = set(resplit["splits"]["train"])
        for path in images:
            target = path.relative_to(ROOT).as_posix()
            ref = choose_gt_reference(gt_refs, target, args.seed)["source_image"]
            if ref not in train_paths or ref != resplit["test_references"][target]:
                raise ValueError(f"GT reference is not the preserved training example for {target}")
    crop_refs = load_crop_references() if args.mode == "visual" else None
    settings = {"mode": args.generation_mode, "temperature": args.temperature,
                "top_p": args.top_p, "repetition_penalty": args.repetition_penalty,
                "max_new_tokens": args.max_new_tokens, "max_input_tokens": args.max_input_tokens,
                "seed": args.seed, "queries_per_image": 4 if args.mode == "visual" else 1}
    model_name = {
        "v7-g-811": "V7-G2",
        "v8-n2-whole": "V8-N2 (whole-image)",
    }.get(args.variant, args.variant.upper())
    label = f"{model_name} / {args.mode} / {args.prompt_version}"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "predictions.jsonl"
    start = previous_records(record_path, images, label, settings)
    metadata_path = output / "run_metadata.json"
    split_label = "test" if args.split == "test" else "validation"
    metadata = {"model": label, "model_path": str(model_path), f"{split_label}_split": str(split),
                f"{split_label}_images": len(images), "test_used_for_training": False,
                "prompt_file": str(prompt_path), "prompt_sha256": digest(prompt_path),
                "reference_source": "fold0/train only" if args.mode != "none" else None,
                "generation": settings}
    if whole_image:
        metadata["training_state_sha256"] = digest(model_path / "trainer_state.json")
        metadata["fixed_reference"] = fixed_reference
    if resplit is not None:
        metadata["resplit_manifest_sha256"] = digest(args.resplit_manifest)
    if metadata_path.is_file() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Run metadata changed; refusing to append to {record_path}")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_names = {path.name for path in random.Random(args.seed).sample(images, min(args.render_count, len(images)))}
    if start == len(images):
        print(f"Already complete: {label}, {start} images")
        return
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True,
                                      torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to("cuda").eval()
    compare = output / "compare"
    compare.mkdir(exist_ok=True)
    with record_path.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for image_path in images[start:]:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            truth = ground_truth(split / "labels" / f"{image_path.stem}.txt")
            references = {}
            prompts = {}
            answers = {}
            predictions = []
            rejected = 0
            if args.mode in ("none", "gt"):
                prompt = (p04 + SIZE.format(width=image.width, height=image.height)
                          if args.prompt_version == "P04" else
                          alternate[args.mode].format(width=image.width, height=image.height))
                example = None
                if args.mode == "gt":
                    target = image_path.relative_to(ROOT).as_posix()
                    ref = fixed_reference or choose_gt_reference(gt_refs, target, args.seed)
                    with Image.open(ref["image"]) as opened:
                        example = opened.convert("RGB")
                    if args.prompt_version == "P04":
                        prompt += GT_SUFFIX
                    references["gt"] = ref["source_image"]
                torch.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
                answer = predict(model, processor, tokenizer, image, args, prompt, example)
                if example is not None:
                    example.close()
                predictions, rejected = parse_predictions(answer)
                prompts["all"] = prompt
                answers["all"] = answer
            else:
                prompt = (visual_prompt(p04, image.width, image.height)
                          if args.prompt_version == "P04" else
                          alternate["visual"].format(width=image.width, height=image.height))
                for category in CLASSES:
                    ref = choose_crop_reference(crop_refs, category, image_path.name, args.seed)
                    with Image.open(ref["image"]) as opened:
                        example = opened.convert("RGB")
                    torch.manual_seed(args.seed)
                    torch.cuda.manual_seed_all(args.seed)
                    answer = predict(model, processor, tokenizer, image, args, prompt, example)
                    example.close()
                    parsed, invalid = parse_predictions(answer)
                    predictions.extend(parsed)
                    rejected += invalid
                    prompts[category] = prompt
                    answers[category] = answer
                    references[category] = {"source_image": ref["source_image"],
                                            "crop": ref["image"]}
            if image_path.name in render_names:
                left = draw_panel(image, truth, f"GT: {len(truth)}")
                right = draw_panel(image, predictions, f"Prediction: {len(predictions)}")
                canvas = Image.new("RGB", (image.width * 2, image.height))
                canvas.paste(left, (0, 0))
                canvas.paste(right, (image.width, 0))
                canvas.save(compare / image_path.name, quality=90)
                left.close()
                right.close()
                canvas.close()
            record = {"image": str(image_path), "model": label, "prompt": prompts,
                      "references": references, "answer": answers,
                      "ground_truth": truth, "predictions": predictions,
                      "task": "class_detection", "rejected_parsed_boxes": rejected,
                      "generation": settings}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            image.close()
            print(f"{label}: {image_path.name} GT={len(truth)} predicted={len(predictions)} rejected={rejected}", flush=True)
    print(f"Saved {len(images)} {split_label} predictions to {record_path}")


if __name__ == "__main__":
    main()
