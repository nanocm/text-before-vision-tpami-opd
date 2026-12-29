# Copyright 2025 Bytedance Ltd. and/or its affiliates
"""Unit tests for expert-knowledge OPD math helpers."""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from verl.trainer.ppo.vgs_like_opd import (
    build_auxiliary_log_probs,
    clip_log_delta,
    compute_expert_knowledge_loss,
    compute_reverse_kl_per_token,
)


def test_clip_log_delta_bounds():
    log_a = torch.tensor([[5.0, -20.0]])
    log_b = torch.tensor([[0.0, 0.0]])
    out = clip_log_delta(log_a, log_b, clip_c=10.0)
    assert torch.all(out <= 10.0)
    assert torch.all(out >= -10.0)
    assert float(out[0, 0]) == 5.0
    assert float(out[0, 1]) == -10.0


def test_build_auxiliary_no_explosion_and_detach():
    log_base = torch.randn(2, 3, 5, requires_grad=True)
    log_ref_new = torch.randn(2, 3, 5)
    # Make log_ref_old extremely small on some coords to stress delta
    log_ref_old = torch.full((2, 3, 5), -80.0)
    log_q_star = build_auxiliary_log_probs(log_base, log_ref_new, log_ref_old, clip_c=10.0)
    assert torch.isfinite(log_q_star).all()
    # stop-gradient: q* must not carry grads from log_base
    assert log_q_star.grad_fn is None or not any(
        getattr(n, "requires_grad", False) for n in (log_q_star,)
    )
    # Explicit: adding a dependent loss on q* should not populate log_base.grad via q*
    loss = log_q_star.sum()
    # log_q_star is detached from log_base, so backward should not reach log_base
    # (no graph). Calling backward on a non-connected tensor is a no-op / error;
    # verify detach property instead:
    assert not log_q_star.requires_grad


def test_reverse_kl_matches_hand_formula():
    logits_p = torch.randn(2, 4, 6)
    logits_q = torch.randn(2, 4, 6)
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    kl = compute_reverse_kl_per_token(log_p, log_q)
    p = log_p.exp()
    expected = (p * (log_p - log_q)).sum(-1)
    assert torch.allclose(kl, expected, atol=1e-5)


def test_expert_knowledge_loss_lambda_zero_equals_opd():
    torch.manual_seed(0)
    b, t, k = 2, 5, 8
    student = F.log_softmax(torch.randn(b, t, k, requires_grad=True), dim=-1)
    # Keep a leaf that feeds student for grad checks via reparameterization
    student_logits = torch.randn(b, t, k, requires_grad=True)
    student = F.log_softmax(student_logits, dim=-1)
    student_base = F.log_softmax(torch.randn(b, t, k), dim=-1)
    teacher = F.log_softmax(torch.randn(b, t, k), dim=-1)
    teacher_expert = F.log_softmax(torch.randn(b, t, k), dim=-1)
    response_mask = torch.ones(b, t)
    old_log_probs = student.detach()[..., 0]  # unused when is_clip is None; shape wrong
    # token log-probs for IS are separate; disable IS
    token_log_probs = torch.randn(b, t)

    self_distillation_config = types.SimpleNamespace(
        full_logit_distillation=True,
        distillation_topk=k,
        distillation_add_tail=False,
        is_clip=None,
    )
    expert_cfg = types.SimpleNamespace(
        delta_clip_c=10.0,
        lambda_exk=0.0,
        eta_mode="fixed",
        eta=1.0,
    )

    loss, metrics = compute_expert_knowledge_loss(
        student_log_probs=token_log_probs,
        student_base_log_probs=token_log_probs,
        teacher_log_probs=token_log_probs,
        teacher_expert_log_probs=token_log_probs,
        response_mask=response_mask,
        self_distillation_config=self_distillation_config,
        expert_knowledge_config=expert_cfg,
        old_log_probs=None,
        student_topk_log_probs=student,
        student_base_topk_log_probs=student_base,
        teacher_topk_log_probs=teacher,
        teacher_expert_topk_log_probs=teacher_expert,
        loss_agg_mode="token-mean",
    )

    # Pure OPD reference
    student_r = student - torch.logsumexp(student, dim=-1, keepdim=True)
    teacher_expert_r = teacher_expert - torch.logsumexp(teacher_expert, dim=-1, keepdim=True)
    opd_ref = compute_reverse_kl_per_token(student_r, teacher_expert_r).mean()

    assert abs(metrics["vgs_opd/ell_exk"]) < 1e-5 or metrics["vgs_opd/lambda_exk"] == 0.0
    assert torch.allclose(loss, opd_ref, atol=1e-5)
    assert metrics["vgs_opd/eta"] == 1.0


def test_expert_knowledge_loss_finite_with_extreme_teacher_gap():
    torch.manual_seed(1)
    b, t, k = 2, 4, 6
    student_logits = torch.randn(b, t, k, requires_grad=True)
    student = F.log_softmax(student_logits, dim=-1)
    student_base = F.log_softmax(torch.randn(b, t, k), dim=-1)
    teacher = torch.full((b, t, k), -50.0)
    teacher = F.log_softmax(teacher, dim=-1)
    teacher_expert = F.log_softmax(torch.randn(b, t, k) * 5, dim=-1)
    response_mask = torch.ones(b, t)
    token_log_probs = torch.randn(b, t)

    self_distillation_config = types.SimpleNamespace(
        full_logit_distillation=True,
        distillation_topk=k,
        distillation_add_tail=True,
        is_clip=None,
    )
    expert_cfg = types.SimpleNamespace(
        delta_clip_c=10.0,
        lambda_exk=0.5,
        eta_mode="fixed",
        eta=1.0,
    )
    loss, metrics = compute_expert_knowledge_loss(
        student_log_probs=token_log_probs,
        student_base_log_probs=token_log_probs,
        teacher_log_probs=token_log_probs,
        teacher_expert_log_probs=token_log_probs,
        response_mask=response_mask,
        self_distillation_config=self_distillation_config,
        expert_knowledge_config=expert_cfg,
        student_topk_log_probs=student,
        student_base_topk_log_probs=student_base,
        teacher_topk_log_probs=teacher,
        teacher_expert_topk_log_probs=teacher_expert,
        loss_agg_mode="token-mean",
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert metrics["vgs_opd/ell_opd"] >= 0.0
