#!/usr/bin/env python3
"""Prepare the shared XLRS-Bench-lite Arrow set into this experiment's outputs.

The converter is read from the existing FVPO evaluation package. All generated
manifest, image, and receipt files stay under this project's output directory."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--arrow-root', type=Path, default=Path.home()/'wfx/datasets/initiacms/XLRS-Bench-lite')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1]/'outputs/xlrs_bench')
    p.add_argument('--verify-existing', action='store_true')
    args = p.parse_args()
    args.arrow_root = args.arrow_root.resolve()
    args.out = args.out.resolve()
    fvpo = Path.home()/'wfx/projects/fvpo'
    converter = fvpo/'scripts/prepare_xlrs_from_arrow.py'
    args.out.mkdir(parents=True, exist_ok=True)
    image_root = args.out/'images'
    manifest = args.out/'questions.jsonl'
    if manifest.exists() or image_root.exists():
        raise SystemExit(f'Output already exists, choose a fresh directory: {args.out}')
    mode = 'verify-existing' if args.verify_existing else 'extract'
    env = dict(os.environ)
    env['PYTHONPATH'] = str(fvpo/'src') + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [sys.executable, '-u', str(converter), '--arrow-root', str(args.arrow_root), '--image-root', str(image_root), '--questions-out', str(manifest), '--image-mode', mode]
    subprocess.run(cmd, check=True, env=env, cwd=fvpo)
    receipt = {'status':'prepared', 'arrow_root':str(args.arrow_root), 'questions':str(manifest), 'image_root':str(image_root)}
    (args.out/'prepare_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, ensure_ascii=False))
if __name__ == '__main__':
    main()
