# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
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
"""
Core functions to implement PPO algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to
implement PPO
"""

from collections import defaultdict

import numpy as np
import torch

import verl.utils.torch_functional as verl_F


class AdaptiveKLController:
    """
    Adaptive KL controller described in the paper:
    https://arxiv.org/pdf/1909.08593.pdf
    """

    def __init__(self, init_kl_coef, target_kl, horizon):
        self.value = init_kl_coef
        self.target = target_kl
        self.horizon = horizon

    def update(self, current_kl, n_steps):
        target = self.target
        proportional_error = np.clip(current_kl / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.value *= mult


class FixedKLController:
    """Fixed KL controller."""

    def __init__(self, kl_coef):
        self.value = kl_coef

    def update(self, current_kl, n_steps):
        pass


def get_kl_controller(kl_ctrl):
    if kl_ctrl.type == "fixed":
        return FixedKLController(kl_coef=kl_ctrl.kl_coef)
    elif kl_ctrl.type == "adaptive":
        assert kl_ctrl.horizon > 0, f"horizon must be larger than 0. Got {kl_ctrl.horizon}"
        return AdaptiveKLController(init_kl_coef=kl_ctrl.kl_coef, target_kl=kl_ctrl.target_kl, horizon=kl_ctrl.horizon)
    else:
        raise NotImplementedError


def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: torch.Tensor,
    lam: torch.Tensor,
):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        values: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length). [EOS] mask. The token after [EOS] have mask zero.
        gamma: `(float)`
            discounted factor used in RL
        lam: `(float)`
            lambda value when computing Generalized Advantage Estimation (https://arxiv.org/abs/1506.02438)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    with torch.no_grad():
        lastgaelam = 0
        advantages_reversed = []
        gen_len = token_level_rewards.shape[-1]

        for t in reversed(range(gen_len)):
            nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
            delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lam * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)

        returns = advantages + values
        advantages = verl_F.masked_whiten(advantages, response_mask)
    return advantages, returns

def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: str = True,
):
    """
    Compute advantage for GRPO, operating only on Outcome reward
    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        norm_adv_by_std_in_grpo: (bool)
            whether to scale the GRPO advantage.
            If True, the advantage is scaled by the std, as in the original GRPO.
            If False, the advantage is not scaled, as in Dr.GRPO (https://arxiv.org/abs/2503.20783).

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
        scores = scores.unsqueeze(-1)

    group_adv = scores
    seq_len = token_level_rewards.size(1)
    
    lam = 0.9
    turns_list = []          
    turn_rewards_list = []   
    for i in range(bsz):
        mask = response_mask[i]
        rewards = token_level_rewards[i]

        turns = []
        start = None
        for t in range(seq_len):
            if mask[t] == 1 and start is None:
                start = t
            if mask[t] == 0 and start is not None:
                turns.append((start, t - 1))
                start = None
        if start is not None:
            turns.append((start, seq_len - 1))

        turns_list.append(turns)

        turn_rewards = torch.stack([rewards[e] for (_, e) in turns])
        turn_rewards_list.append(turn_rewards)

    discounted_rewards_list = []
    for turn_rewards in turn_rewards_list:
        N = len(turn_rewards)
        discounted = torch.zeros_like(turn_rewards)
        acc = 0.0
        for t in reversed(range(N)):
            acc = turn_rewards[t] + lam * acc
            discounted[t] = acc
        discounted_rewards_list.append(discounted)
    
    step_key2score = defaultdict(list)

    for i in range(bsz):
        disc = discounted_rewards_list[i]
        T = len(disc)
        for j in range(T):
            key = f"{index[i]}-{j}"     
            step_key2score[key].append(disc[j])

    step_mean = {}
    step_std = {}

    for key, vals in step_key2score.items():
        vals = torch.stack(vals)
        if len(vals) == 1:
            step_mean[key] = torch.tensor(0.0)
            step_std[key] = torch.tensor(1.0)
        else:
            step_mean[key] = vals.mean()
            step_std[key] = vals.std()

    discounted_adv_list = []
    for i in range(bsz):
        disc = discounted_rewards_list[i]
        T = len(disc)

        adv_turn = torch.zeros_like(disc)
        for j in range(T):
            key = f"{index[i]}-{j}"
            adv_turn[j] = (disc[j] - step_mean[key]) / (step_std[key] + epsilon)
        discounted_adv_list.append(adv_turn)
    
    final_scores = torch.zeros(bsz, seq_len)

    for i in range(bsz):
        turns = turns_list[i]
        step_adv = discounted_adv_list[i]         
        fused_adv = (group_adv[i] + step_adv) / 2 

        for j, (s, e) in enumerate(turns):
            final_scores[i, s:e+1] = fused_adv[j]
            
    final_scores = final_scores * response_mask

    return final_scores, final_scores

# def compute_grpo_outcome_advantage(
#     token_level_rewards: torch.Tensor,
#     response_mask: torch.Tensor,
#     index: np.ndarray,
#     epsilon: float = 1e-6,
#     norm_adv_by_std_in_grpo: str = True,
# ):
#     """
#     Compute advantage for GRPO, operating only on Outcome reward
#     (with only one scalar reward for each response).
#     Args:
#         token_level_rewards: `(torch.Tensor)`
#             shape: (bs, response_length)
#         response_mask: `(torch.Tensor)`
#             shape: (bs, response_length)
#         norm_adv_by_std_in_grpo: (bool)
#             whether to scale the GRPO advantage.
#             If True, the advantage is scaled by the std, as in the original GRPO.
#             If False, the advantage is not scaled, as in Dr.GRPO (https://arxiv.org/abs/2503.20783).

#     Returns:
#         advantages: `(torch.Tensor)`
#             shape: (bs, response_length)
#         Returns: `(torch.Tensor)`
#             shape: (bs, response_length)
#     """
#     scores = token_level_rewards.sum(dim=-1)

#     id2score = defaultdict(list)
#     id2mean = {}
#     id2std = {}

#     with torch.no_grad():
#         bsz = scores.shape[0]
#         for i in range(bsz):
#             id2score[index[i]].append(scores[i])
#         for idx in id2score:
#             if len(id2score[idx]) == 1:
#                 id2mean[idx] = torch.tensor(0.0)
#                 id2std[idx] = torch.tensor(1.0)
#             elif len(id2score[idx]) > 1:
#                 id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
#                 id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
#             else:
#                 raise ValueError(f"no score in prompt index: {idx}")
#         for i in range(bsz):
#             if norm_adv_by_std_in_grpo:
#                 scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
#             else:
#                 scores[i] = scores[i] - id2mean[index[i]]
#         scores = scores.unsqueeze(-1) * response_mask

#     return scores, scores


def compute_grpo_sd_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    teacher_log_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_valid_mask: torch.Tensor = None,
    grpo_sd_lambda: float = 0.5,
    grpo_sd_eps_w: float = 0.5,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
):
    """
    Compute GRPO advantage with self-distillation token-level credit assignment.

    Combines GRPO's sequence-level advantage with a token-level credit signal
    derived from the teacher-student log-probability gap.

    Algorithm:
        1. Sequence-level advantage A^(i) from GRPO (group-relative outcome reward).
        2. Token-level gap: delta_t = log pi_teacher(y_t) - log pi_student(y_t)
        3. Token weight: w_t = exp(sign(A^(i)) * delta_t), clipped to [1-eps_w, 1+eps_w]
        4. Token advantage: A_tilde_t = A^(i) * ((1-lambda) + lambda * w_t_clipped)

    Args:
        token_level_rewards: (bs, response_length)
        response_mask: (bs, response_length)
        index: (bs,) group ID per sample
        teacher_log_probs: (bs, response_length) teacher log probs
        student_log_probs: (bs, response_length) student log probs
        grpo_sd_lambda: interpolation between uniform and credit-weighted advantage
        grpo_sd_eps_w: clipping range for token weights
        epsilon: numerical stability
        norm_adv_by_std_in_grpo: whether to normalize by std

    Returns:
        advantages: (bs, response_length) token-level modulated advantages
        returns: (bs, response_length) same as advantages
    """
    # Step 1: Standard GRPO outcome advantage (group-relative normalization)
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]

        # Broadcast sequence-level advantage to all tokens
        seq_advantage = scores.unsqueeze(-1) * response_mask  # (bs, response_length)

        # Step 2: Token-level credit from teacher/student gap
        delta_t = (teacher_log_probs - student_log_probs).detach()  # (bs, response_length)
        # Zero out delta_t where teacher has no context → w_t=exp(0)=1, no modulation
        if teacher_valid_mask is not None:
            delta_t = delta_t * teacher_valid_mask
        adv_sign = torch.sign(seq_advantage)
        w_t = torch.exp(adv_sign * delta_t)
        w_t_clipped = torch.clamp(w_t, 1.0 - grpo_sd_eps_w, 1.0 + grpo_sd_eps_w)

        # Step 3: Modulated token-level advantage
        token_advantage = seq_advantage * ((1.0 - grpo_sd_lambda) + grpo_sd_lambda * w_t_clipped)

    return token_advantage, token_advantage


def compute_self_distillation_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    alpha: float = 0.5,
    distill_topk: int = None,
    student_topk_log_probs: torch.Tensor = None,
    teacher_topk_log_probs: torch.Tensor = None,
    loss_agg_mode: str = "token-mean",
):
    """
    Compute self-distillation loss (KL / JSD / reverse KL) based on alpha.

    alpha=0.0 -> Forward KL: KL(teacher || student)
    alpha=1.0 -> Reverse KL: KL(student || teacher)
    0 < alpha < 1 -> Jensen-Shannon Divergence

    When distill_topk is set and topk log_probs are provided, uses top-k
    approximation for the KL computation.

    Args:
        student_log_probs: (bs, response_length) per-token student log probs
        teacher_log_probs: (bs, response_length) per-token teacher log probs
        response_mask: (bs, response_length) mask for valid tokens
        alpha: controls KL variant (0=forward KL, 1=reverse KL, else JSD)
        distill_topk: if set, use top-k log probs for loss computation
        student_topk_log_probs: (bs, response_length, k) top-k student log probs
        teacher_topk_log_probs: (bs, response_length, k) top-k teacher log probs
        loss_agg_mode: aggregation mode for the final scalar loss

    Returns:
        loss: scalar tensor
        metrics: dict of logging metrics
    """
    import torch.nn.functional as F

    metrics = {}

    if distill_topk is not None and student_topk_log_probs is not None and teacher_topk_log_probs is not None:
        # Top-k distillation: add tail bucket for residual probability mass
        # This preserves information about probability outside the top-k,
        # making the KL computation more accurate.
        # Follows SDSR's add_tail approach: append log(1 - sum(topk_probs)) as k+1 dim.
        def add_tail(log_probs):
            """Append tail log-probability bucket: log(1 - sum(exp(log_probs)))."""
            log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True)
            log_s = torch.clamp(log_s, max=-1e-7)  # ensure sum < 1 for valid tail
            tail_log = torch.log(-torch.expm1(log_s))  # log(1 - exp(log_s))
            return torch.cat([log_probs, tail_log], dim=-1)

        student_distill = add_tail(student_topk_log_probs)
        teacher_distill = add_tail(teacher_topk_log_probs)

        if alpha == 0.0:
            # Forward KL: KL(teacher || student)
            kl_loss = F.kl_div(student_distill, teacher_distill, reduction="none", log_target=True)
        elif alpha == 1.0:
            # Reverse KL: KL(student || teacher)
            kl_loss = F.kl_div(teacher_distill, student_distill, reduction="none", log_target=True)
        else:
            alpha_t = torch.tensor(alpha, dtype=student_distill.dtype, device=student_distill.device)
            mixture_log_probs = torch.logsumexp(
                torch.stack([
                    student_distill + torch.log(1 - alpha_t),
                    teacher_distill + torch.log(alpha_t),
                ]),
                dim=0,
            )
            kl_teacher = F.kl_div(mixture_log_probs, teacher_distill, reduction="none", log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_distill, reduction="none", log_target=True)
            kl_loss = torch.lerp(kl_student, kl_teacher, alpha_t)

        per_token_loss = kl_loss.sum(-1)  # sum over vocab/k dimension -> (bs, response_length)
    else:
        # Fallback: per-token KL from scalar log probs (sampled token only)
        # With only the sampled token's log_prob, we can only compute a valid
        # gradient via forward KL direction: teacher_logp - student_logp.
        # Minimizing this pushes student_logp UP toward teacher_logp, which is
        # correct for distillation.
        #
        # Reverse KL (student_logp - teacher_logp) would push student_logp DOWN
        # when minimized — wrong direction. Full reverse KL / JSD require the
        # entire distribution and are handled by the topk branch above.
        per_token_loss = teacher_log_probs.detach() - student_log_probs

    loss = agg_loss(
        loss_mat=per_token_loss,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
    )

    metrics["distill/per_token_loss_mean"] = (per_token_loss.detach() * response_mask).sum().item() / response_mask.sum().clamp(min=1.0).item()
    metrics["distill/alpha"] = alpha

    return loss, metrics


def compute_grpo_sd_advantage_v2(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    teacher_log_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_valid_mask: torch.Tensor = None,
    turn_boundaries: list = None,
    grpo_sd_lambda: float = 0.5,
    grpo_sd_eps_w: float = 0.5,
    turn_level_credit: bool = True,
    within_turn_normalize: bool = True,
    credit_confidence_threshold: float = 0.0,
    turn_level_delta_agg: bool = False,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    concordance_modulation: bool = False,
    concordance_floor: float = 0.1,
    concordance_mode: str = "intersection",
    teacher_topk_logps: torch.Tensor = None,
    student_topk_logps: torch.Tensor = None,
    teacher_topk_indices: torch.Tensor = None,
    student_topk_indices: torch.Tensor = None,
    ensemble_tau: float = 0.5,
    sd_turn_modulation: str = "full",
    delta_group_normalize: bool = False,
    modulation_fn: str = "exp",
    modulation_temp: float = 1.0,
):
    """
    GRPO-SD Advantage V2: Reuses compute_grpo_outcome_advantage's discounted-return
    advantage as the base signal, then applies teacher-based token-level modulation
    on top (bilateral modulation).

    Key design choices:
    1. Base advantage = compute_grpo_outcome_advantage output (discounted return +
       per-step normalization + fusion with group-level GRPO).
    2. Teacher modulation: bilateral (amplify or dampen) based on teacher-student
       logprob gap alignment with advantage direction.
    3. Within-turn normalization of delta_t removes calibration drift.
    4. Confidence gating filters noise from format/common tokens.
    5. turn_level_delta_agg: replace per-token delta_t with per-turn mean.
       Smooths noisy token-level signal into a stable turn-level divergence measure.
       Recommended when using a fixed teacher (teacher_update_rate=0).
       Mutually exclusive with within_turn_normalize — if both True, turn_level_delta_agg
       takes precedence.
    6. Concordance-Gated Adaptive Modulation (CGAM): when enabled, uses teacher's
       probability mass within student's top-k as a reliability signal to make
       lambda adaptive per-token. High overlap → trust teacher signal. Low overlap
       → fall back to pure base advantage.

    Args:
        token_level_rewards: (bs, response_length) per-token rewards
        response_mask: (bs, response_length) valid response tokens
        index: (bs,) group ID per sample
        teacher_log_probs: (bs, response_length) teacher log probs
        student_log_probs: (bs, response_length) student log probs
        teacher_valid_mask: (bs, response_length) 1 where teacher has context
        turn_boundaries: list of length bs (unused, kept for API compat)
        grpo_sd_lambda: strength of teacher modulation (0=no modulation, 1=full)
        grpo_sd_eps_w: clipping range for w_t: [1-eps, 1+eps]
        turn_level_credit: unused (base advantage always uses discounted return)
        within_turn_normalize: if True, zero-mean normalize delta_t within each turn
        credit_confidence_threshold: only modulate tokens with |delta_t| > threshold
        epsilon: numerical stability
        norm_adv_by_std_in_grpo: whether to normalize by std in GRPO
        concordance_modulation: if True, use CGAM (adaptive lambda based on top-k overlap)
        concordance_floor: minimum concordance value (prevents complete zeroing)
        teacher_topk_logps: (bs, response_length, k) teacher logprobs at student's top-k
        student_topk_logps: (bs, response_length, k) student logprobs at student's top-k
        ensemble_tau: kept for config compatibility; multi-teacher inputs now
            select a single teacher signal instead of fusing teachers. When
            teacher_log_probs is [N, bs, resp_len], the majority delta sign is
            selected first, then the largest |teacher-student delta| within that
            sign group is selected for each token/turn.
        sd_turn_modulation: which turns to apply SD modulation. Options:
            "full" - all turns (default)
            "last" - last 5 turns
            "prefix" - first 5 turns
        delta_group_normalize: if True, z-score normalize delta_t across the
            rollout group (same prompt uid). Removes the systematic drift of
            teacher-student logp gap (student sharpens its own samples over
            training, pushing delta negative) and per-prompt difficulty bias.
            Operates on the selected single-teacher delta_t.
        modulation_fn: "exp" (legacy, exp + bilateral clamp) or "tanh"
            (w_t = 1 + eps_w * tanh(aligned_delta / modulation_temp), symmetric,
            smooth, naturally bounded in [1-eps_w, 1+eps_w], no clipping dead-zone).
        modulation_temp: temperature T for the tanh modulation. With
            delta_group_normalize=True, delta is ~N(0,1) so T=1.0 is a good default.

    Returns:
        advantages: (bs, response_length) token-level modulated advantages
        returns: (bs, response_length) same as advantages
        delta_t_metrics: dict of metrics for wandb logging
    """
    bsz, resp_len = token_level_rewards.shape

    with torch.no_grad():
        # =====================================================================
        # Step 1: Base advantage from compute_grpo_outcome_advantage
        # (discounted return + per-step norm + group-level GRPO, fused 50/50)
        # =====================================================================
        base_advantage, _ = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        # base_advantage: (bs, resp_len) -- already masked and normalized

        # =====================================================================
        # Step 2: Token-level credit from teacher/student gap
        # =====================================================================
        # Multi-teacher selection: teacher_log_probs may be [N, bs, resp_len]
        if teacher_log_probs.dim() == 3:
            N_teachers = teacher_log_probs.size(0)
            delta_t_all = (teacher_log_probs - student_log_probs.unsqueeze(0)).detach()  # [N, bs, rl]

            if teacher_valid_mask is not None and teacher_valid_mask.dim() == 3:
                valid_mask_all = teacher_valid_mask.float()
            else:
                valid_mask_all = response_mask.unsqueeze(0).expand_as(delta_t_all).float()
            delta_t_all = delta_t_all * valid_mask_all

            # Turn-level delta aggregation per teacher
            if turn_level_delta_agg:
                for j in range(N_teachers):
                    for i in range(bsz):
                        mask = response_mask[i]
                        valid_mask = valid_mask_all[j, i]
                        combined_mask = mask * valid_mask
                        turns = []
                        start = None
                        for t in range(resp_len):
                            if mask[t] == 1 and start is None:
                                start = t
                            if mask[t] == 0 and start is not None:
                                turns.append((start, t))
                                start = None
                        if start is not None:
                            turns.append((start, resp_len))
                        for (ts, te) in turns:
                            turn_valid = combined_mask[ts:te]
                            valid_count = turn_valid.sum().clamp(min=1)
                            turn_mean = (delta_t_all[j, i, ts:te] * turn_valid).sum() / valid_count
                            delta_t_all[j, i, ts:te] = turn_mean * turn_valid

            # Select one teacher by majority sign, then strongest magnitude within that sign.
            positive_votes = ((delta_t_all >= 0) * valid_mask_all).sum(dim=0, keepdim=True)
            negative_votes = ((delta_t_all < 0) * valid_mask_all).sum(dim=0, keepdim=True)
            majority_positive = positive_votes >= negative_votes
            majority_sign_mask = torch.where(majority_positive, delta_t_all >= 0, delta_t_all < 0)
            selection_mask = majority_sign_mask & (valid_mask_all > 0)

            magnitudes = delta_t_all.abs().masked_fill(~selection_mask, -1.0)  # [N, bs, rl]
            best_teacher_idx = magnitudes.argmax(dim=0, keepdim=True)  # [1, bs, rl]
            delta_t = torch.gather(delta_t_all, dim=0, index=best_teacher_idx).squeeze(0)  # [bs, rl]

            # Combined valid mask: union
            teacher_valid_mask = (valid_mask_all.sum(dim=0) > 0).float()
            valid_selected = torch.gather(valid_mask_all, dim=0, index=best_teacher_idx).squeeze(0)
            delta_t = delta_t * valid_selected
        else:
            delta_t = (teacher_log_probs - student_log_probs).detach()

            # Zero out where teacher has no context
            if teacher_valid_mask is not None:
                delta_t = delta_t * teacher_valid_mask

        # Within-turn normalization: remove systematic bias, keep relative signal
        if within_turn_normalize and not turn_level_delta_agg:
            # Detect turns from response_mask (same logic as compute_grpo_outcome_advantage)
            for i in range(bsz):
                mask = response_mask[i]
                valid_mask = teacher_valid_mask[i] if teacher_valid_mask is not None else mask
                combined_mask = mask * valid_mask

                # Find turn boundaries from mask gaps
                turns = []
                start = None
                for t in range(resp_len):
                    if mask[t] == 1 and start is None:
                        start = t
                    if mask[t] == 0 and start is not None:
                        turns.append((start, t))
                        start = None
                if start is not None:
                    turns.append((start, resp_len))

                # Normalize delta_t within each turn
                for (ts, te) in turns:
                    turn_valid = combined_mask[ts:te]
                    valid_count = turn_valid.sum().clamp(min=1)
                    turn_delta = delta_t[i, ts:te]
                    turn_mean = (turn_delta * turn_valid).sum() / valid_count
                    delta_t[i, ts:te] = (turn_delta - turn_mean) * turn_valid

        # Turn-level delta aggregation: replace per-token delta_t with per-turn mean.
        # More stable than per-token signal; recommended with fixed teacher (tau=0).
        # (Skipped if already handled in multi-teacher selection path above)
        if turn_level_delta_agg and teacher_log_probs.dim() != 3:
            for i in range(bsz):
                mask = response_mask[i]
                valid_mask = teacher_valid_mask[i] if teacher_valid_mask is not None else mask
                combined_mask = mask * valid_mask

                turns = []
                start = None
                for t in range(resp_len):
                    if mask[t] == 1 and start is None:
                        start = t
                    if mask[t] == 0 and start is not None:
                        turns.append((start, t))
                        start = None
                if start is not None:
                    turns.append((start, resp_len))

                # Replace per-token delta_t with per-turn mean (broadcast)
                for (ts, te) in turns:
                    turn_valid = combined_mask[ts:te]
                    valid_count = turn_valid.sum().clamp(min=1)
                    turn_mean = (delta_t[i, ts:te] * turn_valid).sum() / valid_count
                    delta_t[i, ts:te] = turn_mean

        # =====================================================================
        # Raw per-turn gap stats (pre-group-norm). Operates on the selected
        # single-teacher delta_t, so it works for both single- and multi-teacher
        # candidate paths. When TLA is on, delta_t is turn-piecewise-constant.
        # Captured before group z-score / gating so the raw log-prob magnitude is preserved.
        # =====================================================================
        tla_gap_metrics = {}
        if turn_level_delta_agg:
            tla_gap_means = []
            for i in range(bsz):
                mask = response_mask[i]
                valid_mask = teacher_valid_mask[i] if teacher_valid_mask is not None else mask
                combined_mask = mask * valid_mask
                turns = []
                start = None
                for t in range(resp_len):
                    if mask[t] == 1 and start is None:
                        start = t
                    if mask[t] == 0 and start is not None:
                        turns.append((start, t))
                        start = None
                if start is not None:
                    turns.append((start, resp_len))
                for (ts, te) in turns:
                    turn_valid = combined_mask[ts:te]
                    if turn_valid.sum() > 0:
                        valid_count = turn_valid.sum().clamp(min=1)
                        turn_mean = (delta_t[i, ts:te] * turn_valid).sum() / valid_count
                        tla_gap_means.append(turn_mean)
            if len(tla_gap_means) > 0:
                tla_gap = torch.stack(tla_gap_means)
                tla_abs = tla_gap.abs()
                tla_gap_metrics["grpo_sd/tla_gap_mean"] = tla_gap.mean().item()
                tla_gap_metrics["grpo_sd/tla_gap_abs_mean"] = tla_abs.mean().item()
                tla_gap_metrics["grpo_sd/tla_gap_std"] = tla_gap.std().item() if tla_gap.numel() > 1 else 0.0
                tla_gap_metrics["grpo_sd/tla_gap_abs_max"] = tla_abs.max().item()
                tla_gap_metrics["grpo_sd/tla_n_turns"] = float(tla_gap.numel())
                sorted_abs = torch.sort(tla_abs)[0]
                n_tla = sorted_abs.numel()
                tla_gap_metrics["grpo_sd/tla_gap_abs_p50"] = sorted_abs[int(n_tla * 0.5)].item()
                tla_gap_metrics["grpo_sd/tla_gap_abs_p80"] = sorted_abs[int(n_tla * 0.8)].item()

        # =====================================================================
        # Group-level z-score normalization of delta_t (across rollouts of the
        # same prompt). Removes the systematic calibration drift of the fixed
        # teacher (student logp on its own samples rises over training, pushing
        # delta negative everywhere) and per-prompt difficulty bias, leaving a
        # group-relative "which turns does the teacher endorse more" signal.
        # Applied to the selected single-teacher delta_t.
        # =====================================================================
        if delta_group_normalize:
            valid_pos = (response_mask > 0)
            if teacher_valid_mask is not None:
                valid_pos = valid_pos & (teacher_valid_mask > 0)
            id2rows = defaultdict(list)
            for i in range(bsz):
                id2rows[index[i]].append(i)
            for rows in id2rows.values():
                rows_t = torch.tensor(rows, device=delta_t.device)
                group_valid = valid_pos[rows_t]
                group_delta = delta_t[rows_t]
                vals = group_delta[group_valid]
                if vals.numel() > 1:
                    mu = vals.mean()
                    sigma = vals.std()
                    normed = (group_delta - mu) / (sigma + epsilon)
                else:
                    normed = torch.zeros_like(group_delta)
                # Keep invalid positions at 0 so w_t stays neutral there
                delta_t[rows_t] = normed * group_valid.float()

        # Confidence gating: only modulate where |delta_t| > threshold
        if credit_confidence_threshold > 0:
            confidence_gate = (delta_t.abs() > credit_confidence_threshold).float()
            delta_t = delta_t * confidence_gate

        # =====================================================================
        # Step 2.5: Turn modulation mask (control which turns get SD modulation)
        # =====================================================================
        turn_modulation_mask = torch.ones_like(response_mask, dtype=torch.float32)
        if sd_turn_modulation != "full":
            for i in range(bsz):
                mask = response_mask[i]
                turns = []
                start = None
                for t in range(resp_len):
                    if mask[t] == 1 and start is None:
                        start = t
                    if mask[t] == 0 and start is not None:
                        turns.append((start, t))
                        start = None
                if start is not None:
                    turns.append((start, resp_len))

                n_turns = len(turns)
                if n_turns == 0:
                    continue

                selected_turn_indices = []
                if sd_turn_modulation == "last":
                    # Last 5 turns (or all turns if fewer than 5)
                    selected_turn_indices = list(range(max(0, n_turns - 5), n_turns))
                elif sd_turn_modulation == "prefix":
                    # First 5 turns (or all turns if fewer than 5)
                    selected_turn_indices = list(range(min(5, n_turns)))

                # Apply modulation only to selected turns (non-selected turns get mask=0)
                for turn_idx, (ts, te) in enumerate(turns):
                    if turn_idx not in selected_turn_indices:
                        turn_modulation_mask[i, ts:te] = 0.0

        # =====================================================================
        # Collect delta_t statistics (after normalization + gating)
        # =====================================================================
        delta_t_metrics = {}
        # Raw per-turn aggregated teacher-student gap (pre-group-norm), if collected.
        delta_t_metrics.update(tla_gap_metrics)
        # Only compute stats on valid (non-zero) positions
        valid_positions = (response_mask > 0)
        if teacher_valid_mask is not None:
            valid_positions = valid_positions & (teacher_valid_mask > 0)
        valid_delta = delta_t[valid_positions]
        if valid_delta.numel() > 0:
            abs_valid_delta = valid_delta.abs()
            # Filter out exact zeros (from gating) for percentile computation
            nonzero_mask = abs_valid_delta > 0
            nonzero_delta = abs_valid_delta[nonzero_mask]

            delta_t_metrics["grpo_sd/delta_t_normed_mean"] = valid_delta.mean().item()
            delta_t_metrics["grpo_sd/delta_t_normed_abs_mean"] = abs_valid_delta.mean().item()
            delta_t_metrics["grpo_sd/delta_t_normed_max"] = abs_valid_delta.max().item()
            delta_t_metrics["grpo_sd/delta_t_normed_min"] = abs_valid_delta.min().item()

            if nonzero_delta.numel() > 0:
                sorted_delta = torch.sort(nonzero_delta).values
                n = sorted_delta.numel()
                delta_t_metrics["grpo_sd/delta_t_normed_p30"] = sorted_delta[int(n * 0.3)].item()
                delta_t_metrics["grpo_sd/delta_t_normed_p50"] = sorted_delta[int(n * 0.5)].item()
                delta_t_metrics["grpo_sd/delta_t_normed_p80"] = sorted_delta[int(n * 0.8)].item()
            else:
                delta_t_metrics["grpo_sd/delta_t_normed_p30"] = 0.0
                delta_t_metrics["grpo_sd/delta_t_normed_p50"] = 0.0
                delta_t_metrics["grpo_sd/delta_t_normed_p80"] = 0.0

            # Ratio of tokens that pass confidence gating
            delta_t_metrics["grpo_sd/delta_t_active_ratio"] = (nonzero_mask.float().sum() / valid_positions.float().sum()).item()

        # =====================================================================
        # Step 3: Direction-sensitive weight (bilateral modulation)
        # =====================================================================
        # w_t logic:
        #   adv > 0 (good sample) + delta_t > 0 (teacher agrees) → amplify positive signal
        #   adv > 0 (good sample) + delta_t < 0 (teacher disagrees) → dampen positive signal
        #   adv < 0 (bad sample) + delta_t < 0 (teacher agrees it's bad) → amplify penalty
        #   adv < 0 (bad sample) + delta_t > 0 (teacher disagrees) → dampen penalty
        adv_sign = torch.sign(base_advantage)
        aligned_delta = adv_sign * delta_t  # positive when teacher agrees with advantage direction

        if modulation_fn == "tanh":
            # Symmetric, smooth, naturally bounded in [1-eps, 1+eps]:
            # no clipping dead-zone, gradient of w wrt delta is continuous.
            w_t_clipped = 1.0 + grpo_sd_eps_w * torch.tanh(aligned_delta / max(modulation_temp, 1e-8))
            w_t = w_t_clipped
        else:
            # Legacy: exp + bilateral clamp. Asymmetric: hits the upper bound at
            # delta=log(1+eps) but the lower bound only at delta=log(1-eps).
            w_t = torch.exp(aligned_delta)
            # Bilateral clamp: [1-eps_w, 1+eps_w]
            w_t_clipped = torch.clamp(w_t, 1.0 - grpo_sd_eps_w, 1.0 + grpo_sd_eps_w)

        # =====================================================================
        # Step 4: Concordance-Gated Adaptive Modulation (CGAM)
        # =====================================================================
        if concordance_modulation:
            if concordance_mode == "intersection" and teacher_topk_indices is not None and student_topk_indices is not None:
                # c_t = |teacher_topk ∩ student_topk| / k
                # teacher_topk_indices: [bs, resp_len, k], student_topk_indices: [bs, resp_len, k]
                k = student_topk_indices.size(-1)
                # Use sorted indices + searchsorted for memory-efficient intersection count
                teacher_sorted, _ = teacher_topk_indices.sort(dim=-1)
                student_sorted, _ = student_topk_indices.sort(dim=-1)
                # For each student token, binary search in teacher's sorted top-k
                # searchsorted returns insertion point; check if value at that point matches
                insert_pos = torch.searchsorted(teacher_sorted, student_sorted)  # [bs, resp_len, k]
                insert_pos = insert_pos.clamp(max=k - 1)  # prevent out of bounds
                matched = torch.gather(teacher_sorted, dim=-1, index=insert_pos) == student_sorted
                c_t = matched.float().sum(dim=-1) / k  # [bs, resp_len], ∈ [0, 1]

                # Apply floor to prevent complete zeroing
                c_t = c_t.clamp(min=concordance_floor)

            elif concordance_mode == "ratio" and teacher_topk_logps is not None and student_topk_logps is not None:
                # c_t = teacher_mass / student_mass within student's top-k
                teacher_mass = teacher_topk_logps.exp().sum(dim=-1)  # [bs, resp_len]
                student_mass = student_topk_logps.exp().sum(dim=-1)  # [bs, resp_len]
                c_t = teacher_mass / student_mass.clamp(min=1e-8)  # [bs, resp_len]
                c_t = c_t.clamp(max=1.5)  # cap to prevent extreme amplification

                # Apply floor to prevent complete zeroing
                c_t = c_t.clamp(min=concordance_floor)
            else:
                # Fallback: no concordance data available, use uniform c_t = 1.0
                c_t = torch.ones(bsz, resp_len, device=token_level_rewards.device)

            # Mask: only apply concordance where teacher has valid context
            if teacher_valid_mask is not None:
                # For positions without teacher context, set c_t = 1.0 (no attenuation)
                # so that when lambda is computed, those positions still get lambda * 0 = 0
                # (because delta_t is already zeroed at those positions)
                c_t = torch.where(teacher_valid_mask > 0, c_t, torch.ones_like(c_t))

            # Adaptive lambda: per-token modulation strength
            lambda_t = grpo_sd_lambda * c_t  # [bs, resp_len]

            # Concordance metrics
            valid_positions = (response_mask > 0)
            if teacher_valid_mask is not None:
                valid_positions = valid_positions & (teacher_valid_mask > 0)
            valid_c = c_t[valid_positions]
            if valid_c.numel() > 0:
                delta_t_metrics["grpo_sd/c_t_mean"] = valid_c.mean().item()
                delta_t_metrics["grpo_sd/c_t_std"] = valid_c.std().item()
                delta_t_metrics["grpo_sd/concordance_mode"] = concordance_mode
                delta_t_metrics["grpo_sd/concordance_mean"] = valid_c.mean().item()
                delta_t_metrics["grpo_sd/concordance_std"] = valid_c.std().item()
                delta_t_metrics["grpo_sd/concordance_min"] = valid_c.min().item()
                delta_t_metrics["grpo_sd/concordance_max"] = valid_c.max().item()
                sorted_c = torch.sort(valid_c).values
                n_c = sorted_c.numel()
                delta_t_metrics["grpo_sd/concordance_p20"] = sorted_c[int(n_c * 0.2)].item()
                delta_t_metrics["grpo_sd/concordance_p50"] = sorted_c[int(n_c * 0.5)].item()
                delta_t_metrics["grpo_sd/concordance_p80"] = sorted_c[int(n_c * 0.8)].item()
                delta_t_metrics["grpo_sd/effective_lambda_mean"] = (lambda_t[valid_positions]).mean().item()

                # Turn-level concordance stats (aggregated)
                turn_concordances = []
                for i in range(bsz):
                    mask_i = response_mask[i]
                    tv_mask_i = teacher_valid_mask[i] if teacher_valid_mask is not None else mask_i
                    combined = mask_i * tv_mask_i
                    turns_i = []
                    start = None
                    for t in range(resp_len):
                        if mask_i[t] == 1 and start is None:
                            start = t
                        if mask_i[t] == 0 and start is not None:
                            turns_i.append((start, t))
                            start = None
                    if start is not None:
                        turns_i.append((start, resp_len))
                    for (ts, te) in turns_i:
                        turn_valid = combined[ts:te]
                        if turn_valid.sum() > 0:
                            turn_c = (c_t[i, ts:te] * turn_valid).sum() / turn_valid.sum()
                            turn_concordances.append(turn_c.item())
                if turn_concordances:
                    tc = torch.tensor(turn_concordances)
                    delta_t_metrics["grpo_sd/turn_concordance_mean"] = tc.mean().item()
                    delta_t_metrics["grpo_sd/turn_concordance_std"] = tc.std().item()
                    delta_t_metrics["grpo_sd/turn_concordance_min"] = tc.min().item()

            # Final advantage with adaptive lambda
            # Apply turn modulation mask: where mask=1 use modulated adv, where mask=0 use base adv
            modulated_advantage = base_advantage * ((1.0 - lambda_t) + lambda_t * w_t_clipped)
            token_advantage = base_advantage + turn_modulation_mask * (modulated_advantage - base_advantage)
        else:
            # =====================================================================
            # Step 4 (fallback): Fixed lambda modulation
            # =====================================================================
            # Apply turn modulation mask: where mask=1 use modulated adv, where mask=0 use base adv
            modulated_advantage = base_advantage * ((1.0 - grpo_sd_lambda) + grpo_sd_lambda * w_t_clipped)
            token_advantage = base_advantage + turn_modulation_mask * (modulated_advantage - base_advantage)

    return token_advantage, token_advantage, delta_t_metrics


def compute_grpo_pass_k_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
):
    """
    Compute advantage for Pass@k using a GRPO-style outcome reward formulation.
    Only the best response per group gets a non-zero advantage: r_max - r_second_max.

    Implemented as described in https://arxiv.org/abs/2503.19595.

    Args:
        token_level_rewards: (bs, response_length)
        response_mask: (bs, response_length)
        index: (bs,) → group ID per sample
        epsilon: float for numerical stability
        norm_adv_by_std_in_grpo: if True, normalize advantage by std within group

    Returns:
        advantages: (bs, response_length)
        returns: (bs, response_length)
    """
    scores = token_level_rewards.sum(dim=-1)  # (bs,)
    advantages = torch.zeros_like(scores)

    id2scores = defaultdict(list)
    id2indices = defaultdict(list)

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            idx = index[i]
            id2scores[idx].append(scores[i])
            id2indices[idx].append(i)

        for idx in id2scores:
            rewards = torch.stack(id2scores[idx])  # (k,)
            if rewards.numel() < 2:
                raise ValueError(f"Pass@k requires at least 2 samples per group. Got {rewards.numel()} for group {idx}.")
            topk, topk_idx = torch.topk(rewards, 2)
            r_max, r_second_max = topk[0], topk[1]
            i_max = id2indices[idx][topk_idx[0].item()]
            advantage = r_max - r_second_max
            if norm_adv_by_std_in_grpo:
                std = torch.std(rewards)
                advantage = advantage / (std + epsilon)
            advantages[i_max] = advantage

    advantages = advantages.unsqueeze(-1) * response_mask
    return advantages, advantages


def compute_reinforce_plus_plus_baseline_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: torch.Tensor, epsilon: float = 1e-6):
    """
    Compute advantage for RF++-baseline (https://arxiv.org/abs/2501.03262), operating only on Outcome reward
    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            scores[i] = scores[i] - id2mean[index[i]]

        scores = scores.unsqueeze(-1).tile([1, response_length]) * response_mask
        scores = verl_F.masked_whiten(scores, response_mask) * response_mask

    return scores, scores


def compute_rloo_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: np.ndarray, epsilon: float = 1e-6):
    """
    Compute advantage for RLOO based on https://arxiv.org/abs/2402.14740
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            response_num = len(id2score[index[i]])
            if response_num > 1:
                scores[i] = scores[i] * response_num / (response_num - 1) - id2mean[index[i]] * response_num / (response_num - 1)
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores


def compute_reinforce_plus_plus_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, gamma: torch.Tensor):
    """
    Compute advantage for REINFORCE++.
    This implementation is based on the paper: https://arxiv.org/abs/2501.03262
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """

    with torch.no_grad():
        returns = torch.zeros_like(token_level_rewards)
        running_return = 0

        for t in reversed(range(token_level_rewards.shape[1])):
            running_return = token_level_rewards[:, t] + gamma * running_return
            returns[:, t] = running_return
            # Reset after EOS
            running_return = running_return * response_mask[:, t]

        advantages = verl_F.masked_whiten(returns, response_mask)
        advantages = advantages * response_mask

    return advantages, returns


def compute_remax_outcome_advantage(token_level_rewards: torch.Tensor, reward_baselines: torch.Tensor, response_mask: torch.Tensor):
    """
    Compute advantage for ReMax, operating only on Outcome reward
    This implementation is based on the paper: https://arxiv.org/abs/2310.10505

    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        reward_baselines: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """

    with torch.no_grad():
        returns = (token_level_rewards * response_mask).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
        advantages = returns - reward_baselines.unsqueeze(-1) * response_mask

    return advantages, returns


def compute_rewards(token_level_scores, old_log_prob, ref_log_prob, kl_ratio):
    kl = old_log_prob - ref_log_prob
    return token_level_scores - kl * kl_ratio


def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str):
    """
    Aggregate the loss matrix into a scalar.
    Args:
        loss_mat: `(torch.Tensor)`
            shape: (bs, response_length)
        loss_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        loss_agg_mode: (str) choices: "token-mean" /
                                      "seq-mean-token-sum" /
                                      "seq-mean-token-mean" /
                                      "seq-mean-token-sum-norm" /
            "token-mean" is the default behavior
    Returns:
        loss: `a scalar torch.Tensor`
            aggregated loss
    """
    if loss_agg_mode == "token-mean":
        loss = verl_F.masked_mean(loss_mat, loss_mask)
    elif loss_agg_mode == "seq-mean-token-sum":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)  # token-sum
        loss = torch.mean(seq_losses)  # seq-mean
    elif loss_agg_mode == "seq-mean-token-mean":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1)  # token-mean
        loss = torch.mean(seq_losses)  # seq-mean
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        loss = torch.sum(seq_losses) / loss_mask.shape[-1]  # The divisor
        # (loss_mask.shape[-1]) should ideally be constant
        # throughout training to well-replicate the DrGRPO paper.
        # TODO: Perhaps add user-defined normalizer argument to
        # agg_loss to ensure divisor stays constant throughout.
    else:
        raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")

    return loss


def compute_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1122
    Args:
        old_log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        cliprange: (float)
            The clip range used in PPO. See https://arxiv.org/abs/1707.06347
        cliprange_low: (float)
            The lower clip range used in PPO.
        cliprange_high: (float)
            The higher clip range used in PPO.
        clip_ratio_c: (float) default: 3.0
            The lower bound of the ratio for dual-clip PPO, See https://arxiv.org/pdf/1912.09729
        loss_agg_mode: (str) see `agg_loss`

    Returns:
        pg_loss: `a scalar torch.Tensor`
            policy gradient loss computed via PPO
        pg_clipfrac: (float)
            the fraction of policy gradient loss being clipped
        ppo_kl: (float)
            the estimated KL divergence between the latest updating policy and the old sampling policy
        pg_clipfrac_lower: (float)
            the fraction of policy gradient loss being clipped when the advantage is negative
    """
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_entropy_loss(logits, response_mask, loss_agg_mode: str = "token-mean"):
    """Compute categorical entropy loss (For backward compatibility)

    Args:
        logits: `(torch.Tensor)`
            shape: (bs, response_length, vocab_size)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        entropy: a scalar torch.Tensor

    """
    # compute entropy
    token_entropy = verl_F.entropy_from_logits(logits)  # (bs, response_len)
    entropy_loss = agg_loss(loss_mat=token_entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    return entropy_loss


def compute_value_loss(vpreds: torch.Tensor, returns: torch.Tensor, values: torch.Tensor, response_mask: torch.Tensor, cliprange_value: float, loss_agg_mode: str = "token-mean"):
    """Compute the value loss. Copied from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1151

    Args:
        vpreds (`torch.FloatTensor`):
            Predicted values of the value head, shape (`batch_size`, `response_length`)
        values (`torch.FloatTensor`):
            Old values of value head, shape (`batch_size`, `response_length`)
        returns: (`torch.FloatTensor`):
            Ground truth returns, shape (`batch_size`, `response_length`)
        response_mask: `(torch.Tensor)`
            Mask for tokens to calculate value function losses. # TODO: Rename to `state_mask`.
        loss_agg_mode: (str) see `agg_loss`

    Returns:
        vf_loss: a scalar (`torch.FloatTensor`):
            value function loss
        vf_clipfrac: a float
            The ratio of vf being clipped

    """
    vpredclipped = verl_F.clip_by_value(vpreds, values - cliprange_value, values + cliprange_value)
    vf_losses1 = (vpreds - returns) ** 2
    vf_losses2 = (vpredclipped - returns) ** 2
    clipped_vf_losses = torch.max(vf_losses1, vf_losses2)
    vf_loss = agg_loss(loss_mat=clipped_vf_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    vf_clipfrac = verl_F.masked_mean(torch.gt(vf_losses2, vf_losses1).float(), response_mask)
    return vf_loss, vf_clipfrac


def kl_penalty(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty) -> torch.FloatTensor:
    """Compute KL divergence given logprob and ref_logprob.
    Copied from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1104

    Args:
        logprob:
        ref_logprob:

    Returns:

    """
    if kl_penalty == "kl":
        return logprob - ref_logprob

    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()

    if kl_penalty == "mse":
        return 0.5 * (logprob - ref_logprob).square()

    # J. Schulman. Approximating kl divergence, 2020.
    # # URL http://joschu.net/blog/kl-approx.html.
    if kl_penalty == "low_var_kl":
        kl = ref_logprob - logprob
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)

    if kl_penalty == "full":
        # so, here logprob and ref_logprob should contain the logits for every token in vocabulary
        raise NotImplementedError

    raise NotImplementedError
