#!/usr/bin/env python3
"""Apply the local vLLM-Ascend Qwen2.5-VL compatibility fix.

The installed vLLM and vLLM-Ascend revisions have different multimodal
embedding interfaces.  This idempotent patch keeps the model usable when the
runner omits the placeholder mask."""
from pathlib import Path
import site

OLD = '''        if is_multimodal is None:
            raise ValueError(
                "`get_input_embeddings` now requires `is_multimodal` arg, "
                "please update your model runner according to "
                "https://github.com/vllm-project/vllm/pull/16229.")
'''
NEW = '''        if is_multimodal is None:
            # vLLM-Ascend 0.11.0rc3 can omit the placeholder mask when the
            # runner and model interface come from different vLLM revisions.
            # Qwen2.5-VL uses the image/video pad token IDs as placeholders.
            config = self.config
            token_ids = (getattr(config, "image_token_id", None),
                         getattr(config, "video_token_id", None))
            is_multimodal = torch.zeros_like(input_ids, dtype=torch.bool)
            for token_id in token_ids:
                if token_id is not None:
                    is_multimodal |= input_ids == token_id
            if not bool(is_multimodal.any()):
                raise ValueError(
                    "Qwen2.5-VL multimodal embeddings were provided without "
                    "a placeholder-token mask")
'''

roots = [Path(p) for p in site.getsitepackages()]
files = [root / "vllm_ascend/models/qwen2_5_vl.py" for root in roots]
files += [root / "vllm_ascend/models/qwen2_5_vl_without_padding.py" for root in roots]
changed = 0
for path in files:
    if not path.exists():
        continue
    text = path.read_text()
    if OLD in text:
        path.write_text(text.replace(OLD, NEW, 1))
        changed += 1
    elif NEW in text:
        continue
    else:
        raise SystemExit(f"compatibility pattern missing in {path}")
print(f"patched {changed} vLLM-Ascend source file(s)")
