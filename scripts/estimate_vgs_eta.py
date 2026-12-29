#!/usr/bin/env python3
"""Offline estimate of gradient-norm eta for expert-knowledge OPD.

Usage:
    /home/wanghaoyu/miniconda3/envs/verl/bin/python scripts/estimate_vgs_eta.py \\
        --lambda-exk 0.5 --delta-clip-c 10.0

This script synthesizes small random log-prob tensors (no model load) and
reports eta = ||grad ell_opd|| / ||grad (ell_opd + lambda_exk * ell_exk)||
with respect to a toy student parameter that linearly mixes into student log-probs.

Write the printed eta into:
  actor_rollout_ref.actor.self_distillation.expert_knowledge.eta
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from verl.trainer.ppo.vgs_like_opd import (  # noqa: E402
    build_auxiliary_log_probs,
    compute_reverse_kl_per_token,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate fixed eta for expert-knowledge OPD.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--lambda-exk", type=float, default=0.5)
    parser.add_argument("--delta-clip-c", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8, help="Average eta over this many random draws.")
    return parser.parse_args()


def _grad_norm(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = None
    for g in grads:
        if g is None:
            continue
        sq = g.detach().float().pow(2).sum()
        total = sq if total is None else total + sq
    if total is None:
        return 0.0
    return float(total.sqrt().item())


def estimate_one(args: argparse.Namespace, device: torch.device) -> float:
    b, t, v = args.batch_size, args.seq_len, args.vocab
    # Toy trainable scalar that shifts student logits.
    scale = torch.nn.Parameter(torch.tensor(1.0, device=device))

    base_logits = torch.randn(b, t, v, device=device)
    student_logits = base_logits * scale
    student_base_logits = torch.randn(b, t, v, device=device)
    teacher_logits = torch.randn(b, t, v, device=device)
    teacher_expert_logits = teacher_logits + 0.3 * torch.randn(b, t, v, device=device)

    student = torch.log_softmax(student_logits, dim=-1)
    student_base = torch.log_softmax(student_base_logits, dim=-1)
    teacher = torch.log_softmax(teacher_logits, dim=-1)
    teacher_expert = torch.log_softmax(teacher_expert_logits, dim=-1)

    log_q_star = build_auxiliary_log_probs(
        log_base=student_base,
        log_ref_new=teacher_expert,
        log_ref_old=teacher,
        clip_c=args.delta_clip_c,
    )
    # Renormalize q* (already from log_softmax of raw+delta via build + log_softmax again)
    log_q_star = torch.log_softmax(log_q_star, dim=-1)

    mask = torch.ones(b, t, device=device)
    ell_opd = (compute_reverse_kl_per_token(student, teacher_expert) * mask).mean()
    ell_exk = (compute_reverse_kl_per_token(student, log_q_star) * mask).mean()
    combined = ell_opd + args.lambda_exk * ell_exk

    norm_opd = _grad_norm(ell_opd, [scale])
    norm_tot = _grad_norm(combined, [scale])
    if norm_tot < 1e-12:
        return 1.0
    return norm_opd / norm_tot


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    etas = [estimate_one(args, device) for _ in range(args.steps)]
    mean_eta = sum(etas) / len(etas)
    print(f"lambda_exk={args.lambda_exk} delta_clip_c={args.delta_clip_c}")
    print(f"eta samples: {[round(e, 6) for e in etas]}")
    print(f"recommended eta (mean): {mean_eta:.6f}")
    print("Set actor_rollout_ref.actor.self_distillation.expert_knowledge.eta to this value.")


if __name__ == "__main__":
    main()
