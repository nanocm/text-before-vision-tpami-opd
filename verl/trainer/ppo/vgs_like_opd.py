# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Expert-knowledge OPD loss helpers (four-model auxiliary-target distillation)."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss


def clip_log_delta(log_a: torch.Tensor, log_b: torch.Tensor, clip_c: float) -> torch.Tensor:
    """Return clip(log_a - log_b, -clip_c, clip_c)."""
    return torch.clamp(log_a - log_b, min=-float(clip_c), max=float(clip_c))


def build_auxiliary_log_probs(
    log_base: torch.Tensor,
    log_ref_new: torch.Tensor,
    log_ref_old: torch.Tensor,
    clip_c: float,
) -> torch.Tensor:
    """Construct unnormalized log q* = stopgrad(log_base) + clip(log_ref_new - log_ref_old).

    Caller must renormalize (log-softmax / add_tail) on the distill support before KL.
    """
    delta = clip_log_delta(log_ref_new, log_ref_old, clip_c)
    return log_base.detach() + delta


def _prepare_distill_log_probs(
    student_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    *,
    add_tail: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optionally add a tail bucket, then return (student, target) log-probs on a common support."""

    def add_tail_bucket(log_probs: torch.Tensor) -> torch.Tensor:
        log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True)
        log_s = torch.clamp(log_s, max=-1e-7)
        tail_log = torch.log(-torch.expm1(log_s))
        return torch.cat([log_probs, tail_log], dim=-1)

    def renorm(log_probs: torch.Tensor) -> torch.Tensor:
        return log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)

    if add_tail:
        return add_tail_bucket(student_log_probs), add_tail_bucket(target_log_probs)
    return renorm(student_log_probs), renorm(target_log_probs)


def compute_reverse_kl_per_token(
    student_distill_log_probs: torch.Tensor,
    target_distill_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-token KL(student || target) = sum_v student(v) * (log student(v) - log target(v)).

    Implements D_KL(p || q) via F.kl_div(input=log q, target=log p, log_target=True).
    """
    # torch_npu currently returns a detached tensor for ``F.kl_div`` when
    # ``log_target=True``.  Expand the KL expression explicitly so the loss
    # keeps its gradient with respect to the student distribution.
    student_probs = student_distill_log_probs.exp()
    return (student_probs * (student_distill_log_probs - target_distill_log_probs)).sum(-1)


def compute_expert_knowledge_loss(
    student_log_probs: torch.Tensor,
    student_base_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    teacher_expert_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    self_distillation_config: Any,
    expert_knowledge_config: Any,
    old_log_probs: Optional[torch.Tensor] = None,
    student_topk_log_probs: Optional[torch.Tensor] = None,
    student_base_topk_log_probs: Optional[torch.Tensor] = None,
    teacher_topk_log_probs: Optional[torch.Tensor] = None,
    teacher_expert_topk_log_probs: Optional[torch.Tensor] = None,
    student_all_log_probs: Optional[torch.Tensor] = None,
    student_base_all_log_probs: Optional[torch.Tensor] = None,
    teacher_all_log_probs: Optional[torch.Tensor] = None,
    teacher_expert_all_log_probs: Optional[torch.Tensor] = None,
    self_distillation_mask: Optional[torch.Tensor] = None,
    loss_agg_mode: str = "token-mean",
    rollout_is_weights: Optional[torch.Tensor] = None,
    batch_num_tokens: Optional[int] = None,
    global_batch_size: Optional[int] = None,
    loss_scale_factor: Optional[int] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute eta * (ell_opd + lambda_exk * ell_exk).

    All distill log-probs must share the student top-k support when top-k distillation is used.
    """
    metrics: dict[str, Any] = {}

    loss_mask = response_mask
    if self_distillation_mask is not None:
        loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)

    if not self_distillation_config.full_logit_distillation:
        raise ValueError("expert-knowledge OPD requires full_logit_distillation=True")

    use_topk = self_distillation_config.distillation_topk is not None
    if use_topk:
        required = (
            student_topk_log_probs,
            student_base_topk_log_probs,
            teacher_topk_log_probs,
            teacher_expert_topk_log_probs,
        )
        if any(t is None for t in required):
            raise ValueError("top-k expert-knowledge OPD requires topk log-probs for all four roles.")
        student_d = student_topk_log_probs
        student_base_d = student_base_topk_log_probs
        teacher_d = teacher_topk_log_probs
        teacher_expert_d = teacher_expert_topk_log_probs
    else:
        required = (
            student_all_log_probs,
            student_base_all_log_probs,
            teacher_all_log_probs,
            teacher_expert_all_log_probs,
        )
        if any(t is None for t in required):
            raise ValueError("full-logit expert-knowledge OPD requires all_log_probs for all four roles.")
        student_d = student_all_log_probs
        student_base_d = student_base_all_log_probs
        teacher_d = teacher_all_log_probs
        teacher_expert_d = teacher_expert_all_log_probs

    add_tail = bool(self_distillation_config.distillation_add_tail) if use_topk else False

    # Auxiliary target q* on the same support as the student distill distribution.
    log_q_star = build_auxiliary_log_probs(
        log_base=student_base_d,
        log_ref_new=teacher_expert_d,
        log_ref_old=teacher_d,
        clip_c=float(expert_knowledge_config.delta_clip_c),
    )

    student_for_opd, teacher_expert_for_opd = _prepare_distill_log_probs(
        student_d, teacher_expert_d, add_tail=add_tail
    )
    student_for_exk, q_star_for_exk = _prepare_distill_log_probs(student_d, log_q_star, add_tail=add_tail)

    raw_opd = compute_reverse_kl_per_token(student_for_opd, teacher_expert_for_opd)
    raw_exk = compute_reverse_kl_per_token(student_for_exk, q_star_for_exk)

    lambda_exk = float(expert_knowledge_config.lambda_exk)
    raw_combined = raw_opd + lambda_exk * raw_exk

    weighted = raw_combined
    is_clip = self_distillation_config.is_clip
    if is_clip is not None:
        if old_log_probs is None:
            raise ValueError("old_log_probs is required for distillation IS ratio.")
        negative_approx_kl = (student_log_probs - old_log_probs).detach()
        negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
        ratio = torch.exp(negative_approx_kl).clamp(max=is_clip)
        weighted = weighted * ratio

    if rollout_is_weights is not None:
        weighted = weighted * rollout_is_weights

    valid_token_count = loss_mask.sum().clamp(min=1.0)
    if batch_num_tokens is None:
        batch_num_tokens = valid_token_count

    metrics["vgs_opd/ell_opd_token_mean"] = (
        verl_F.masked_sum(raw_opd, loss_mask) / valid_token_count
    ).detach().item()
    metrics["vgs_opd/ell_exk_token_mean"] = (
        verl_F.masked_sum(raw_exk, loss_mask) / valid_token_count
    ).detach().item()
    metrics["vgs_opd/raw_combined_token_mean"] = (
        verl_F.masked_sum(raw_combined, loss_mask) / valid_token_count
    ).detach().item()
    metrics["vgs_opd/lambda_exk"] = lambda_exk
    metrics["vgs_opd/delta_clip_c"] = float(expert_knowledge_config.delta_clip_c)
    if self_distillation_mask is None:
        metrics["vgs_opd/self_distillation_mask.mean()"] = 1.0
    else:
        metrics["vgs_opd/self_distillation_mask.mean()"] = self_distillation_mask.float().mean().detach().item()
    metrics["vgs_opd/num_distill_tokens"] = loss_mask.sum().detach().item()

    # Aggregate component losses for logging / online-eta callers.
    ell_opd = agg_loss(
        loss_mat=raw_opd,
        loss_mask=loss_mask,
        loss_agg_mode=loss_agg_mode,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=loss_scale_factor,
    )
    ell_exk = agg_loss(
        loss_mat=raw_exk,
        loss_mask=loss_mask,
        loss_agg_mode=loss_agg_mode,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=loss_scale_factor,
    )
    combined = agg_loss(
        loss_mat=weighted,
        loss_mask=loss_mask,
        loss_agg_mode=loss_agg_mode,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=loss_scale_factor,
    )

    eta_mode = expert_knowledge_config.eta_mode
    if eta_mode == "fixed":
        eta = float(expert_knowledge_config.eta)
        loss = eta * combined
    elif eta_mode == "online":
        # Caller must apply online eta via apply_online_eta before backward.
        # Here we return the unscaled combined loss and expose ell_opd for grad-norm ratio.
        eta = float(expert_knowledge_config.eta)
        loss = combined
    else:
        raise ValueError(f"Unknown eta_mode: {eta_mode}")

    metrics["vgs_opd/eta"] = eta
    metrics["vgs_opd/eta_mode"] = 0.0 if eta_mode == "fixed" else 1.0
    metrics["vgs_opd/ell_opd"] = ell_opd.detach().item()
    metrics["vgs_opd/ell_exk"] = ell_exk.detach().item()

    # Stash tensors for online-eta path (not logged).
    metrics["_ell_opd_tensor"] = ell_opd
    metrics["_combined_tensor"] = combined

    return loss, metrics


def apply_online_eta(
    combined_loss: torch.Tensor,
    ell_opd: torch.Tensor,
    params: list[torch.nn.Parameter],
    eps: float = 1e-8,
) -> tuple[torch.Tensor, float]:
    """Scale combined_loss so that ||grad|| matches ||grad ell_opd||.

    Returns (eta * combined_loss, eta).
    """
    trainable = [p for p in params if p.requires_grad]
    if not trainable:
        return combined_loss, 1.0

    grads_opd = torch.autograd.grad(ell_opd, trainable, retain_graph=True, allow_unused=True)
    grads_tot = torch.autograd.grad(combined_loss, trainable, retain_graph=True, allow_unused=True)

    def _norm(grads) -> torch.Tensor:
        total = None
        for g in grads:
            if g is None:
                continue
            sq = g.detach().float().pow(2).sum()
            total = sq if total is None else total + sq
        if total is None:
            return torch.tensor(0.0, device=combined_loss.device)
        return total.sqrt()

    norm_opd = _norm(grads_opd)
    norm_tot = _norm(grads_tot)
    eta = (norm_opd / norm_tot.clamp(min=eps)).clamp(max=1e3).item()
    return combined_loss * eta, eta
