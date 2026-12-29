#!/usr/bin/env python3
"""Resume Text-Before-Vision rank downloads through Proxy1 with HTTP ranges."""

from __future__ import annotations

import argparse
import concurrent.futures
import time
from pathlib import Path

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="~/wfx/models/initiacms/Text-Before-Vision")
    parser.add_argument("--repo", default="initiacms/Text-Before-Vision")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--proxy", default="http://127.0.0.1:17890")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--first-rank", type=int, default=0)
    parser.add_argument("--last-rank", type=int, default=7)
    return parser.parse_args()


def download_rank(rank: int, args: argparse.Namespace) -> str:
    model_dir = Path(args.model_dir).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    name = f"model_world_size_8_rank_{rank}.pt"
    target = model_dir / name
    part = model_dir / f"{name}.part"
    url = hf_hub_url(args.repo, name, endpoint=args.endpoint)
    proxy = {"http": args.proxy, "https": args.proxy}
    info = get_hf_file_metadata(url, proxies=proxy)
    if info.size is None:
        raise RuntimeError(f"Hugging Face metadata has no size for {name}")
    total = int(info.size)
    if target.is_file() and target.stat().st_size == total:
        return f"rank {rank} already complete"
    current = part.stat().st_size if part.exists() else 0
    if current > total:
        part.unlink()
        current = 0
    session = requests.Session()
    session.proxies.update(proxy)
    chunk = args.chunk_mib * 1024 * 1024
    started = time.time()
    while current < total:
        end = min(current + chunk, total) - 1
        try:
            response = session.get(
                info.location,
                headers={"Range": f"bytes={current}-{end}"},
                timeout=(20, 300),
            )
            if response.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {response.status_code}")
            data = response.content
            expected = end - current + 1
            if len(data) != expected:
                raise RuntimeError(f"short response {len(data)} != {expected}")
            with part.open("ab") as stream:
                stream.write(data)
            current = end + 1
            rate = current / max(time.time() - started, 0.1) / 1024 / 1024
            print(f"rank={rank} bytes={current}/{total} rate={rate:.2f}MiB/s", flush=True)
        except Exception as exc:
            print(f"rank={rank} retry at {current}: {exc}", flush=True)
            time.sleep(2)
            info = get_hf_file_metadata(url, proxies=proxy)
    part.replace(target)
    return f"rank {rank} complete"


def main() -> None:
    args = parse_args()
    ranks = range(args.first_rank, args.last_rank + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_rank, rank, args) for rank in ranks]
        for future in concurrent.futures.as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
