#!/usr/bin/env python3
"""Generate repeated XLRS predictions for the original Pass@k protocol."""
from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image


TOOL_SYSTEM_PROMPT = """You are a helpful assistant.

You may call image_zoom_in_tool to inspect a region of an image. Return a JSON
object inside <tool_call></tool_call> with this shape:
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [x1, y1, x2, y2], "image_index": 0}}
The image_index field is optional. After receiving a tool response, provide the
final answer inside <answer></answer>.
"""
TOOL_CONTINUATION = (
    "\nThink first, call image_zoom_in_tool if needed, then answer. Format strictly as "
    "<think>...</think> <tool_call>...</tool_call> (if tools are needed) "
    "<answer>...</answer>."
)


def letters(text: str) -> str:
    text = text or ""
    answer_blocks = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if answer_blocks:
        text = answer_blocks[-1]
    text = re.sub(r"<tool_call>.*?</tool_call>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    explicit = re.findall(
        r"(?:final answer|correct answer|best answer|answer is|answer)\s*[:\-]?\s*[\(\[]?([A-Ea-e])",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    matches = re.findall(r"\(([A-Ea-e])\)", text)
    if not matches:
        matches = re.findall(r"(?<![A-Za-z])([A-Ea-e])(?![A-Za-z])", text or "")
    if not matches:
        matches = re.findall(r"[A-Ea-e]", text or "")
    return "".join(sorted({item.upper() for item in matches}))


def image_part(image_path: Path) -> dict:
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def crop_image_part(image_path: Path, bbox: list[float]) -> dict:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        left, top, right, bottom = (int(round(value)) for value in bbox[:4])
        left = max(0, min(left, width - 1))
        top = max(0, min(top, height - 1))
        right = max(left + 1, min(right, width))
        bottom = max(top + 1, min(bottom, height))
        crop = image.crop((left, top, right, bottom))
        max_pixels = 4096 * 4096
        if crop.width * crop.height > max_pixels:
            scale = (max_pixels / (crop.width * crop.height)) ** 0.5
            crop = crop.resize((max(28, int(crop.width * scale)), max(28, int(crop.height * scale))), Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        crop.save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def parse_tool_call(text: str) -> dict | None:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text or "", flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if payload.get("name") != "image_zoom_in_tool":
        return None
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or not isinstance(arguments.get("bbox_2d"), list) or len(arguments["bbox_2d"]) < 4:
        return None
    return arguments


def request(
    endpoint: str,
    model: str,
    row: dict,
    image_root: Path,
    timeout: int,
    temperature: float,
    tool_turns: int,
) -> str:
    content = [image_part(image_root / image_name) for image_name in row["local_images"]]
    content.append({"type": "text", "text": row["prompt"] + TOOL_CONTINUATION})
    messages = [{"role": "system", "content": TOOL_SYSTEM_PROMPT}, {"role": "user", "content": content}]
    response_text = ""
    for _ in range(tool_turns + 1):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 512,
        }
        req = Request(
            endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=timeout) as response:
            result = json.loads(response.read())
        response_text = result["choices"][0]["message"].get("content", "") or ""
        if "<answer>" in response_text.lower() or not parse_tool_call(response_text):
            return response_text
        arguments = parse_tool_call(response_text)
        image_index = arguments.get("image_index", 0)
        if not isinstance(image_index, int) or not 0 <= image_index < len(row["local_images"]):
            image_index = 0
        tool_content = [
            {"type": "text", "text": "<tool_response>"},
            crop_image_part(image_root / row["local_images"][image_index], arguments["bbox_2d"]),
            {"type": "text", "text": TOOL_CONTINUATION},
            {"type": "text", "text": "</tool_response>"},
        ]
        messages.extend([
            {"role": "assistant", "content": response_text},
            {"role": "user", "content": tool_content},
        ])
    return "" if parse_tool_call(response_text) else response_text


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--questions", type=Path, default=root / "outputs/xlrs_bench/questions.jsonl")
    parser.add_argument("--image-root", type=Path, default=root / "outputs/xlrs_bench/images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--tool-turns", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1 or args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("invalid samples or shard arguments")

    rows = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines()]
    tasks = []
    for row_index, row in enumerate(rows):
        for run_index in range(args.samples):
            if (row_index * args.samples + run_index) % args.shard_count == args.shard_index:
                tasks.append((row_index, run_index, row))

    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"predictions_shard_{args.shard_index:02d}.jsonl"
    started = time.time()

    def run(task: tuple[int, int, dict]) -> dict:
        row_index, run_index, row = task
        last_error = ""
        for attempt in range(3):
            try:
                raw = request(
                    args.api_base, args.model, row, args.image_root, args.timeout, args.temperature, args.tool_turns
                )
                return {
                    "id": row["id"],
                    "row_index": row_index,
                    "run_index": run_index,
                    "prediction": letters(raw),
                    "raw": raw,
                    "answer": letters(row["answer"]),
                    "category": row["category"],
                }
            except Exception as exc:
                last_error = repr(exc)
                time.sleep(2**attempt)
        return {
            "id": row["id"],
            "row_index": row_index,
            "run_index": run_index,
            "prediction": "",
            "raw": "",
            "answer": letters(row["answer"]),
            "category": row["category"],
            "error": last_error,
        }

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if index % 100 == 0 or index == len(tasks):
                print(json.dumps({"completed": index, "total": len(tasks), "seconds": round(time.time() - started, 1)}), flush=True)
    records.sort(key=lambda item: (item["row_index"], item["run_index"]))
    output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
