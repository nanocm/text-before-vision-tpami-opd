#!/usr/bin/env python3
"""Audit the upstream SFT annotations and resolve every referenced image."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def audit(path: Path, media_dir: Path) -> dict[str, object]:
    rows = json.loads(path.read_text())
    roles = Counter()
    image_counts = Counter()
    missing: list[str] = []
    malformed: list[str] = []
    for row in rows:
        messages = row.get("messages")
        images = row.get("images") or []
        image_counts[str(len(images))] += 1
        if not isinstance(messages, list) or len(messages) < 2:
            malformed.append(str(row.get("id", "unknown")))
        else:
            for message in messages:
                roles[str(message.get("role"))] += 1
        for image in images:
            candidate = Path(image) if os.path.isabs(image) else media_dir / image
            if not candidate.is_file():
                missing.append(image)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path),
        "sha256": digest,
        "samples": len(rows),
        "roles": dict(roles),
        "image_counts": dict(image_counts),
        "missing_images": len(missing),
        "missing_image_examples": missing[:10],
        "malformed_samples": len(malformed),
        "malformed_examples": malformed[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--media-dir", type=Path, default=Path("/root/wfx/datasets/initiacms"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    results = [audit(path, args.media_dir) for path in args.paths]
    print(json.dumps({"media_dir": str(args.media_dir), "datasets": results}, indent=2))
    if any(item["missing_images"] or item["malformed_samples"] for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
