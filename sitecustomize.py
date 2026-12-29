"""Project startup hooks.

The Qwen2.5-VL compatibility fix is applied to the vLLM-Ascend package by
``scripts/patch_vllm_ascend_qwen25.py``.  Keeping Python startup side-effect
free is important because Ray starts a runtime-env agent before launching
workers.
"""
