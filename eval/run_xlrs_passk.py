#!/usr/bin/env python3
"""Generate repeated XLRS predictions for the original Pass@k protocol."""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


def letters(text: str) -> str:
    matches = re.findall(r"\(([A-Ea-e])\)", text or "")
    if not matches:
        matches = re.findall(r"(?<![A-Za-z])([A-Ea-e])(?![A-Za-z])", text or "")
    if not matches:
        matches = re.findall(r"[A-Ea-e]", text or "")
    return "".join(sorted({item.upper() for item in matches}))


def request(endpoint: str, model: str, row: dict, image_root: Path, timeout: int, temperature: float) -> str:
    content = [{"type": "text", "text": row["prompt"]}]
    for image_name in row["local_images"]:
        image_path = image_root / image_name
        mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": 64,
    }
    req = Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read())
    return result["choices"][0]["message"].get("content", "")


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
                raw = request(args.api_base, args.model, row, args.image_root, args.timeout, args.temperature)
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
