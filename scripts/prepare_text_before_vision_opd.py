#!/usr/bin/env python3
"""Check the local prerequisites for Text-Before-Vision expert-knowledge OPD.

The check is deliberately read-only. It never constructs a model or starts Ray,
so it cannot reserve an NPU or launch a rollout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("~/wfx/models").expanduser()
DEFAULT_DATA = Path(
    "~/wfx/datasets/initiacms/Text-Before-Vision/rl/"
    "geollava8k_size12k_all_threads_resized.parquet"
).expanduser()
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/preflight/text_before_vision_opd.json"
DEFAULT_CACHE_ROOT = Path("~/wfx/cache/text_before_vision_opd").expanduser()
os.environ.setdefault("HF_HOME", str(DEFAULT_CACHE_ROOT / "huggingface"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DEFAULT_CACHE_ROOT / "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(DEFAULT_CACHE_ROOT / "transformers"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=os.environ.get("OPD_STUDENT_PATH", str(DEFAULT_MODEL_ROOT / "initiacms/Text-Before-Vision/huggingface")),
        help="Trainable Text-Before-Vision checkpoint in Hugging Face format.",
    )
    parser.add_argument(
        "--student-base-path",
        default=os.environ.get("OPD_STUDENT_BASE_PATH", str(DEFAULT_MODEL_ROOT / "Qwen/Qwen2.5-VL-7B-Instruct")),
    )
    parser.add_argument(
        "--teacher-path",
        default=os.environ.get("OPD_TEACHER_PATH", str(DEFAULT_MODEL_ROOT / "Qwen/Qwen2.5-VL-7B-Instruct")),
    )
    parser.add_argument(
        "--teacher-expert-path",
        default=os.environ.get("OPD_TEACHER_EXPERT_PATH", str(DEFAULT_MODEL_ROOT / "initiacms/Text-Before-Vision/huggingface")),
    )
    parser.add_argument("--data", default=os.environ.get("OPD_TRAIN_FILE", str(DEFAULT_DATA)))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--allow-missing-models", action="store_true")
    return parser.parse_args()


def _weight_files(path: Path) -> list[Path]:
    # A distributed Megatron checkpoint also uses `.pt`, but it is not a
    # Hugging Face model that AutoModel can load. Accept only HF shard formats.
    patterns = ("*.safetensors", "*.bin")
    return sorted({file for pattern in patterns for file in path.glob(pattern) if file.is_file()})


def inspect_model(path_value: str) -> dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    report: dict[str, Any] = {"path": str(path), "exists": path.is_dir(), "weights_complete": False}
    if not path.is_dir():
        report["error"] = "directory does not exist"
        return report

    config_path = path / "config.json"
    report["config_exists"] = config_path.is_file()
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report["model_type"] = config.get("model_type")
        report["architectures"] = config.get("architectures")
        report["hidden_size"] = config.get("hidden_size")
        report["vocab_size"] = config.get("vocab_size")

    index_files = [path / name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")]
    weights = _weight_files(path)
    if any(index.is_file() for index in index_files):
        index_path = next(index for index in index_files if index.is_file())
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        missing = [name for name in shard_names if not (path / name).is_file()]
        report["weight_index"] = index_path.name
        report["weight_shards"] = len(shard_names)
        report["missing_shards"] = missing
        report["weights_complete"] = not missing
    else:
        report["weight_files"] = [file.name for file in weights]
        report["weights_complete"] = bool(weights)

    required_metadata = ("config.json", "tokenizer_config.json", "preprocessor_config.json")
    report["metadata_missing"] = [name for name in required_metadata if not (path / name).is_file()]
    if report["metadata_missing"]:
        report["weights_complete"] = False
    return report


def inspect_data(data_path: str, sample_count: int) -> dict[str, Any]:
    from datasets import load_dataset

    path = Path(data_path).expanduser().resolve()
    report: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        report["error"] = "parquet file does not exist"
        return report

    dataset = load_dataset("parquet", data_files=str(path), split="train")
    report["rows"] = len(dataset)
    report["columns"] = dataset.column_names
    required_columns = {"prompt", "images", "reward_model", "extra_info"}
    report["missing_columns"] = sorted(required_columns.difference(dataset.column_names))

    image_rows = 0
    byte_rows = 0
    path_rows = 0
    prompt_image_rows = 0
    for index in range(len(dataset)):
        row = dataset[index]
        images = row.get("images") or []
        if images:
            image_rows += 1
            first_image = images[0] or {}
            byte_rows += int(first_image.get("bytes") is not None)
            path_rows += int(bool(first_image.get("path")))
        prompt = row.get("prompt") or []
        prompt_image_rows += int("<image>" in json.dumps(prompt, ensure_ascii=False))
    report["rows_with_images"] = image_rows
    report["rows_with_image_bytes"] = byte_rows
    report["rows_with_image_paths"] = path_rows
    report["rows_with_image_placeholder"] = prompt_image_rows

    if sample_count > 0 and len(dataset):
        from PIL import Image
        from transformers import AutoProcessor
        from verl.utils.dataset.vision_utils import process_image

        sample = dataset[0]
        model_path = os.environ.get("OPD_PROCESSOR_PATH", str(DEFAULT_MODEL_ROOT / "Qwen/Qwen2.5-VL-7B-Instruct"))
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        messages = []
        for message in sample["prompt"]:
            message = dict(message)
            content = message.get("content", "")
            if isinstance(content, str):
                content_parts = []
                for part in content.split("<image>"):
                    if part:
                        if content_parts:
                            content_parts.append({"type": "text", "text": part})
                        else:
                            content_parts.append({"type": "text", "text": part})
                    if part != content.split("<image>")[-1]:
                        content_parts.append({"type": "image", "image": process_image(sample["images"][0])})
                message["content"] = content_parts
            messages.append(message)
        raw_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        image = process_image(sample["images"][0])
        assert isinstance(image, Image.Image)
        encoded = processor(text=[raw_prompt], images=[image], return_tensors="pt")
        report["processor"] = {
            "class": type(processor).__name__,
            "model_type": getattr(getattr(processor, "config", None), "model_type", None),
            "input_ids_shape": list(encoded["input_ids"].shape),
            "pixel_values_shape": list(encoded["pixel_values"].shape),
        }
    return report


def inspect_runtime() -> dict[str, Any]:
    import importlib.util
    import torch
    import transformers

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_npu_available": bool(hasattr(torch, "npu") and torch.npu.is_available()),
        "optional_modules": {},
    }
    for name in ("hydra", "omegaconf", "tensordict", "ray", "vllm", "vllm_ascend", "qwen_vl_utils"):
        report["optional_modules"][name] = importlib.util.find_spec(name) is not None
    return report


def main() -> int:
    args = parse_args()
    model_reports = {
        "student": inspect_model(args.model_path),
        "student_base": inspect_model(args.student_base_path),
        "teacher": inspect_model(args.teacher_path),
        "teacher_expert": inspect_model(args.teacher_expert_path),
    }
    data_report = inspect_data(args.data, args.sample_count)
    report = {"models": model_reports, "data": data_report, "runtime": inspect_runtime()}
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    model_errors = [
        f"{role}: {details.get('error', 'weights or metadata are incomplete')}"
        for role, details in model_reports.items()
        if not details.get("weights_complete", False)
    ]
    data_error = bool(data_report.get("error") or data_report.get("missing_columns"))
    if data_error:
        return 2
    if model_errors and not args.allow_missing_models:
        print("Model preflight failed:", file=sys.stderr)
        for error in model_errors:
            print(f"- {error}", file=sys.stderr)
        return 2
    if model_errors:
        print("Model preflight reported incomplete paths with --allow-missing-models.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
