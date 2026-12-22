"""
SDSR Data Parallel Actor for MatchTIR.

Extends DataParallelPPOActor with EMA teacher management for
self-distillation. Supports two distillation modes:

- grpo_sd: Token-level credit modulation of GRPO advantage. The advantage is
  computed externally (ray_trainer) and passed in; the actor just runs normal
  PPO loss on the modulated advantages.

- pure: KL/JSD/reverse-KL distillation loss replaces PPO loss. The teacher
  forward and KL computation happen per micro-batch inside this actor.
"""

import itertools
import logging
import os

import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss,
    compute_self_distillation_loss,
    kl_penalty,
)
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.utils.device import get_torch_device

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class SDSRDataParallelPPOActor(DataParallelPPOActor):
    """
    DataParallelPPOActor extended for self-distillation.

    The EMA teacher update (ref_model = (1-tau)*ref_model + tau*actor_model)
    is handled at the worker level by ActorRolloutRefWorker.update_ref_ema(),
    which is dispatched from the trainer after each update_actor call.

    Supports two distillation_mode values:
    - "grpo_sd": advantage modulation (base class PPO loss is fine)
    - "pure": KL/JSD/reverse-KL loss replaces PPO loss
    """

    def __init__(self, config, actor_module, actor_optimizer=None, sd_config=None):
        super().__init__(config, actor_module, actor_optimizer)
        self.sd_config = sd_config

    def update_policy(self, data: DataProto):
        """Override: dispatch to grpo_sd or pure distillation mode.

        NOTE: EMA teacher update is handled at the worker level
        (ActorRolloutRefWorker.update_ref_ema) after this method returns,
        because the ref model lives in a separate worker instance.
        """
        distillation_mode = "grpo_sd"
        if self.sd_config is not None:
            distillation_mode = self.sd_config.get("distillation_mode", "grpo_sd")

        if distillation_mode == "pure":
            metrics = self._update_policy_pure(data)
        else:
            # grpo_sd: advantage already modulated, use normal PPO loss from base class
            metrics = super().update_policy(data)

        return metrics

    def _update_policy_pure(self, data: DataProto):
        """Per-turn KL/JSD/reverse-KL distillation loss.

        Teacher log_probs are precomputed per-turn in the trainer, then mapped
        back to [batch_size, response_length]. In the actor we simply compute
        the student forward and KL loss between student and teacher log_probs.

        When distill_topk is set, uses top-k approximation:
        - teacher_topk_logps / teacher_topk_indices are precomputed per-turn
        - Student forward gathers log_probs at teacher's top-k indices
        - Loss is computed on the shared k-dimensional simplex
        """
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        alpha = self.sd_config.get("alpha", 0.5)
        distill_topk = self.sd_config.get("distill_topk", None)

        select_keys = [
            "responses", "input_ids", "attention_mask", "position_ids",
            "old_log_probs", "advantages", "teacher_log_probs",
            "teacher_valid_mask",
        ]
        if distill_topk is not None:
            # teacher_topk_logps: teacher gathered at student's top-k indices
            # student_topk_indices: student's own top-k token indices (from old policy)
            if "teacher_topk_logps" in data.batch.keys():
                select_keys.append("teacher_topk_logps")
            if "student_topk_indices" in data.batch.keys():
                select_keys.append("student_topk_indices")
        if multi_turn:
            select_keys.append("loss_mask")
        elif "response_mask" in data.batch:
            select_keys.append("response_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")

        batch = data.select(batch_keys=select_keys).batch
        dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(dataloader):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for mb_data in micro_batches:
                    if isinstance(mb_data, DataProto):
                        mb_dict = {**mb_data.batch.to(get_torch_device().current_device()), **mb_data.non_tensor_batch}
                    else:
                        mb_dict = mb_data.to(get_torch_device().current_device())

                    mb_size = mb_dict["responses"].size(0)
                    responses = mb_dict["responses"]
                    response_length = responses.size(1)
                    attention_mask = mb_dict["attention_mask"]

                    if multi_turn:
                        response_mask = mb_dict["loss_mask"][:, -response_length:]
                    elif "response_mask" in mb_dict:
                        response_mask = mb_dict["response_mask"]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    # Apply teacher_valid_mask: only compute distillation loss for
                    # positions where teacher has meaningful context (tool call or answer)
                    teacher_valid = mb_dict["teacher_valid_mask"][:, -response_length:]
                    response_mask = response_mask * teacher_valid

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode
                    calculate_entropy = entropy_coeff != 0

                    # Check if we have topk data
                    has_topk = ("teacher_topk_logps" in mb_dict
                                and "student_topk_indices" in mb_dict)

                    if has_topk and distill_topk is not None:
                        # Top-k distillation: both teacher and student use student's (old policy) top-k indices
                        # teacher_topk_logps was pre-gathered at these indices by the teacher
                        # student now gathers at the same indices for consistent KL computation
                        student_topk_idx_mb = mb_dict["student_topk_indices"][:, -response_length:, :]
                        result = self._forward_micro_batch(
                            mb_dict, temperature,
                            calculate_entropy=calculate_entropy,
                            topk_indices=student_topk_idx_mb,
                        )
                        student_log_prob = result["log_probs"]
                        entropy = result.get("entropy", None)
                        student_topk_logps = result["topk_logps"]
                        teacher_topk_logps = mb_dict["teacher_topk_logps"][:, -response_length:, :]
                    else:
                        # Scalar fallback
                        entropy, student_log_prob = self._forward_micro_batch(
                            mb_dict, temperature, calculate_entropy=calculate_entropy
                        )
                        student_topk_logps = None
                        teacher_topk_logps = None

                    # Teacher log_probs (precomputed per-turn, mapped to same shape)
                    teacher_log_prob = mb_dict["teacher_log_probs"]

                    # KL distillation loss
                    distill_loss, distill_metrics = compute_self_distillation_loss(
                        student_log_probs=student_log_prob,
                        teacher_log_probs=teacher_log_prob,
                        response_mask=response_mask,
                        alpha=alpha,
                        loss_agg_mode=loss_agg_mode,
                        distill_topk=distill_topk if has_topk else None,
                        student_topk_log_probs=student_topk_logps,
                        teacher_topk_log_probs=teacher_topk_logps,
                    )

                    policy_loss = distill_loss

                    # Entropy bonus
                    if calculate_entropy and entropy is not None:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss - entropy_loss * entropy_coeff
                        distill_metrics["actor/entropy"] = entropy_loss.detach().item()

                    # KL regularization with ref model
                    if self.config.use_kl_loss:
                        ref_log_prob = mb_dict["ref_log_prob"]
                        kld = kl_penalty(logprob=student_log_prob, ref_logprob=ref_log_prob,
                                         kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        distill_metrics["actor/kl_loss"] = kl_loss.detach().item()
                        distill_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (mb_size / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    distill_metrics["actor/distill_loss"] = distill_loss.detach().item()
                    distill_metrics["actor/use_topk"] = 1.0 if has_topk else 0.0
                    append_to_dict(metrics, distill_metrics)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics
