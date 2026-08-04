# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import DataProtoConfig, pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GRPO_SD = "grpo_sd"
    PURE = "pure"
    GRPO_KD = "grpo_kd"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_SD:
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            response_length = grpo_calculation_mask.size(1)
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]
        # Get self-distillation config
        sd_config = data.meta_info.get("sd_config", {})
        grpo_sd_lambda = sd_config.get("grpo_sd_lambda", 0.5)
        grpo_sd_eps_w = sd_config.get("grpo_sd_eps_w", 0.5)
        turn_level_credit = sd_config.get("turn_level_credit", False)
        within_turn_normalize = sd_config.get("within_turn_normalize", False)
        credit_confidence_threshold = sd_config.get("credit_confidence_threshold", 0.0)
        concordance_modulation = sd_config.get("concordance_modulation", False)
        concordance_floor = sd_config.get("concordance_floor", 0.1)
        concordance_mode = sd_config.get("concordance_mode", "intersection")
        turn_level_delta_agg = sd_config.get("turn_level_delta_agg", False)
        ensemble_tau = sd_config.get("ensemble_tau", 0.5)
        sd_turn_modulation = sd_config.get("sd_turn_modulation", "full")
        delta_group_normalize = sd_config.get("delta_group_normalize", False)
        modulation_fn = sd_config.get("modulation_fn", "exp")
        modulation_temp = sd_config.get("modulation_temp", 1.0)

        if turn_level_credit or within_turn_normalize or turn_level_delta_agg:
            # Use V2 with per-turn advantage and within-turn normalization
            turn_boundaries = data.non_tensor_batch.get("turn_boundaries", None)
            if turn_boundaries is not None:
                turn_boundaries = list(turn_boundaries)
            # Multi-teacher: stacked [N, bs, rl] stored in meta_info
            teacher_log_probs = data.meta_info.get("teacher_log_probs_stacked", data.batch["teacher_log_probs"])
            teacher_valid_mask_input = data.meta_info.get("teacher_valid_mask_stacked", data.batch.get("teacher_valid_mask", None))
            advantages, returns, delta_t_metrics = core_algos.compute_grpo_sd_advantage_v2(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                teacher_log_probs=teacher_log_probs,
                student_log_probs=data.batch["old_log_probs"],
                teacher_valid_mask=teacher_valid_mask_input,
                turn_boundaries=turn_boundaries,
                grpo_sd_lambda=grpo_sd_lambda,
                grpo_sd_eps_w=grpo_sd_eps_w,
                turn_level_credit=turn_level_credit,
                within_turn_normalize=within_turn_normalize,
                credit_confidence_threshold=credit_confidence_threshold,
                turn_level_delta_agg=turn_level_delta_agg,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                concordance_modulation=concordance_modulation,
                concordance_floor=concordance_floor,
                concordance_mode=concordance_mode,
                teacher_topk_logps=data.batch.get("teacher_topk_logps", None),
                student_topk_logps=data.batch.get("student_topk_logps", None),
                teacher_topk_indices=data.batch.get("teacher_topk_indices", None),
                student_topk_indices=data.batch.get("student_topk_indices", None),
                ensemble_tau=ensemble_tau,
                sd_turn_modulation=sd_turn_modulation,
                delta_group_normalize=delta_group_normalize,
                modulation_fn=modulation_fn,
                modulation_temp=modulation_temp,
            )
        else:
            # Original V1 behavior
            advantages, returns = core_algos.compute_grpo_sd_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                teacher_log_probs=data.batch["teacher_log_probs"],
                student_log_probs=data.batch["old_log_probs"],
                teacher_valid_mask=data.batch.get("teacher_valid_mask", None),
                grpo_sd_lambda=grpo_sd_lambda,
                grpo_sd_eps_w=grpo_sd_eps_w,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if turn_level_credit or within_turn_normalize or turn_level_delta_agg:
            data.meta_info["delta_t_metrics"] = delta_t_metrics
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.PURE:
        # Pure distillation mode: no RL advantage needed.
        # Set dummy advantages (zeros) — the actor uses KL loss directly.
        response_mask = data.batch["response_mask"]
        data.batch["advantages"] = torch.zeros_like(response_mask, dtype=torch.float32)
        data.batch["returns"] = data.batch["token_level_rewards"]
    elif adv_estimator == AdvantageEstimator.GRPO_KD:
        # GRPO + Advantage-Gated KD: use standard GRPO advantages (no teacher modulation).
        # The KD auxiliary loss is applied in the actor.
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            response_length = grpo_calculation_mask.size(1)
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_SD,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.PURE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO, AdvantageEstimator.GRPO_SD], "only GRPO/GRPO_SD is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path,
                          extra_fields=None):
        """Dump rollout/validation samples as JSONL.

        Args:
            extra_fields: dict of {field_name: list_of_values} with len == len(inputs).
                          Values can be any JSON-serializable type.
        """
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        if extra_fields:
            for k, v in extra_fields.items():
                if len(v) == n:
                    base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped {n} samples to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        # Extra fields for detailed dump
        sample_answers = []
        sample_tool_interactions = []
        sample_turn_boundaries = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            # Collect answer before pop
            ntb = test_batch.non_tensor_batch
            bs = input_ids.size(0)
            if "answer" in ntb:
                sample_answers.extend([str(a) for a in ntb["answer"]])
            else:
                sample_answers.extend([""] * bs)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_inputs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "tools" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools")
            if "codes" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("codes")
            if "unsolved_set" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("unsolved_set")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                self.async_rollout_manager.wake_up()
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
                self.async_rollout_manager.sleep()
            
            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # Collect tool_interactions/turn_boundaries from rollout output
            out_ntb = test_batch.non_tensor_batch
            if "tool_interactions" in out_ntb:
                sample_tool_interactions.extend([
                    ti if ti is not None else [] for ti in out_ntb["tool_interactions"]
                ])
            else:
                sample_tool_interactions.extend([[] for _ in range(output_ids.size(0))])
            if "turn_boundaries" in out_ntb:
                sample_turn_boundaries.extend([
                    tb if tb is not None else [] for tb in out_ntb["turn_boundaries"]
                ])
            else:
                sample_turn_boundaries.extend([[] for _ in range(output_ids.size(0))])

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            # print(result)
            reward_tensor = result["reward_tensor"]

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            # reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            val_extra = {}
            if sample_answers:
                val_extra["answer"] = sample_answers
            if sample_tool_interactions:
                val_extra["tool_interactions"] = sample_tool_interactions
            if sample_turn_boundaries:
                val_extra["turn_boundaries"] = sample_turn_boundaries
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
                extra_fields=val_extra,
            )

        # for key_info, lst in reward_extra_infos_dict.items():
        #     assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        # data_sources = np.concatenate(data_source_lst, axis=0)

        # data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        # metric_dict = {}
        # for data_source, var2metric2val in data_src2var2metric2val.items():
        #     core_var = "acc" if "acc" in var2metric2val else "reward"
        #     for var_name, metric2val in var2metric2val.items():
        #         n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
        #         for metric_name, metric_val in metric2val.items():
        #             if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
        #                 metric_sec = "val-core"
        #             else:
        #                 metric_sec = "val-aux"
        #             pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
        #             metric_dict[pfx] = metric_val
        metric_dict = {}
        metric_dict["solve_f1"] = np.mean(reward_extra_infos_dict["solve_f1"])
        metric_dict["solve_rate"] = np.mean(reward_extra_infos_dict["solve_rate"])
        metric_dict["solve_precision"] = np.mean(reward_extra_infos_dict["solve_precision"])
        print(metric_dict)
        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def _build_teacher_context(self, batch: DataProto, teacher_context_mode: str = "tool_and_answer", teacher_context_lookahead: int = 1):
        """Build per-turn teacher context for self-distillation.

        For each sample and each turn k, constructs a teacher sequence:
          teacher_input_k = [student_prompt_at_turn_k + context_k_tokens + resp_k_tokens]

        Where context_k is ONLY turn k's tool call result (or reference answer for final turn).
        Loss is computed separately per turn, then summed.

        Args:
            batch: DataProto with rollout data
            teacher_context_mode: "tool_only" (only tool call results, no reference answer),
                                  "tool_and_answer" (tool results + reference answer on answer turns),
                                  or "answer_only" (reference answer for every turn, no tool results)

        Returns:
            dict with:
              - teacher_input_ids: [total_turns, max_seq_len] flattened across all samples/turns
              - teacher_attention_mask: [total_turns, max_seq_len]
              - teacher_position_ids: [total_turns, max_seq_len]
              - turn_info: list of dicts mapping each flattened row back to (sample_idx, turn_idx, resp_start, resp_end)
        """
        import json
        import re
        from verl.utils.model import compute_position_id_with_mask

        device = batch.batch["input_ids"].device
        responses = batch.batch["responses"]
        prompts = batch.batch["prompts"]
        batch_size = responses.size(0)
        prompt_len = prompts.size(1)  # padded prompt length

        enable_thinking = self.config.data.get("enable_thinking", True)
        max_teacher_len = self.config.data.max_prompt_length + 2000

        # Gather per-sample data
        tool_interactions_all = batch.non_tensor_batch.get("tool_interactions", [None] * batch_size)
        turn_boundaries_all = batch.non_tensor_batch.get("turn_boundaries", [None] * batch_size)
        answers_all = batch.non_tensor_batch.get("answer", [None] * batch_size)
        raw_prompts_all = batch.non_tensor_batch.get("raw_prompt", [None] * batch_size)
        tools_all = batch.non_tensor_batch.get("tools", [None] * batch_size)

        # Build per-turn teacher sequences
        # Each entry: (sample_idx, turn_idx, teacher_token_ids, resp_start_in_response, resp_end_in_response)
        # A turn is SKIPPED (no distillation loss) if it has no context:
        #   - No tool call in this turn AND
        #   - Model didn't produce <answer> in this turn's response
        turn_entries = []

        for i in range(batch_size):
            boundaries = turn_boundaries_all[i] if turn_boundaries_all[i] is not None else []
            tool_ints = tool_interactions_all[i] if tool_interactions_all[i] is not None else []
            ans = answers_all[i] if answers_all[i] is not None else None
            raw_prompt = raw_prompts_all[i]
            tool_json = tools_all[i] if tools_all[i] is not None else None

            if not boundaries or len(boundaries) == 0:
                # No turns recorded (single turn, no tool calls)
                if teacher_context_mode == "tool_only":
                    # No tool interactions → teacher has no information advantage, skip
                    continue

                resp_mask_i = batch.batch["attention_mask"][i][prompt_len:]
                resp_actual = int(resp_mask_i.sum().item())
                resp_tokens_i = responses[i, :resp_actual]
                resp_text_i = self.tokenizer.decode(resp_tokens_i, skip_special_tokens=False)
                has_answer = bool(re.search(r'<answer>(.*?)</answer>', resp_text_i, re.DOTALL))

                if ans and (teacher_context_mode == "answer_only" or has_answer):
                    context_text = f"Reference answer: {ans}"
                else:
                    # No context available for this mode, skip this sample
                    continue

                teacher_input, teacher_mask = self._build_single_turn_teacher(
                    i, batch, raw_prompt, tool_json, context_text,
                    enable_thinking, max_teacher_len, device
                )
                turn_entries.append({
                    "sample_idx": i,
                    "turn_idx": 0,
                    "teacher_input_ids": teacher_input,
                    "teacher_attention_mask": teacher_mask,
                    "resp_start": 0,
                    "resp_end": resp_actual,
                })
                continue

            # Build tool_interactions lookup by turn number
            tool_int_by_turn = {}
            for ti in tool_ints:
                tool_int_by_turn[ti["turn"]] = ti

            for turn_idx, bd in enumerate(boundaries):
                turn_num = bd["turn"]
                resp_start = bd["resp_start"]  # in response tensor
                resp_end = bd["resp_end"]      # in response tensor

                # Check what context this turn has
                ti = tool_int_by_turn.get(turn_num, None)
                has_tool_call = ti is not None

                # Check if model produced <answer>...</answer> in this turn's response
                resp_tokens_turn = responses[i, resp_start:resp_end]
                resp_text_turn = self.tokenizer.decode(resp_tokens_turn, skip_special_tokens=False)
                has_answer = bool(re.search(r'<answer>(.*?)</answer>', resp_text_turn, re.DOTALL))

                context_parts = []
                if teacher_context_mode == "answer_only":
                    if ans:
                        context_parts.append(f"Reference answer: {ans}")
                else:
                    if has_tool_call:
                        context_parts.append("Below is a tool call and its corresponding result:")
                        context_parts.append(ti["tool_calls_text"])
                        for tr in ti["tool_responses"]:
                            context_parts.append(f"<tool_response>\n{tr}\n</tool_response>")

                    # Lookahead: include future turns' tool calls
                    if teacher_context_lookahead > 1:
                        for future_idx in range(turn_idx + 1, min(turn_idx + teacher_context_lookahead, len(boundaries))):
                            future_turn_num = boundaries[future_idx]["turn"]
                            future_ti = tool_int_by_turn.get(future_turn_num, None)
                            if future_ti is not None:
                                context_parts.append("Below is a tool call and its corresponding result:")
                                context_parts.append(future_ti["tool_calls_text"])
                                for tr in future_ti["tool_responses"]:
                                    context_parts.append(f"<tool_response>\n{tr}\n</tool_response>")

                    if teacher_context_mode == "tool_and_answer" and has_answer and ans:
                        context_parts.append(f"Reference answer: {ans}")

                # Skip turn if no context (no tool call AND no answer)
                if not context_parts:
                    continue

                context_text = "\n".join(context_parts)

                # Build teacher prompt for this turn:
                # = student_prompt_at_turn_k (original prompt + all response tokens before turn k) + context
                # Student prompt at turn k = prompts[i] (original) + responses[i, :resp_start] (previous turns)
                # Teacher prompt = apply_chat_template(raw_prompt + context) + previous response tokens

                # For turn 1: teacher_prompt = chat_template(raw_prompt + context)
                # For turn k>1: teacher_prompt = chat_template(raw_prompt) + response[:resp_start] + context_tokens

                if turn_idx == 0:
                    # First turn: just add context to the original prompt
                    teacher_input, teacher_mask = self._build_single_turn_teacher(
                        i, batch, raw_prompt, tool_json, context_text,
                        enable_thinking, max_teacher_len, device
                    )
                else:
                    # Turn k>1: original prompt tokens + response[0:resp_start] + context
                    teacher_input, teacher_mask = self._build_multi_turn_teacher(
                        i, batch, raw_prompt, tool_json, context_text,
                        resp_start, enable_thinking, max_teacher_len, device
                    )

                turn_entries.append({
                    "sample_idx": i,
                    "turn_idx": turn_idx,
                    "teacher_input_ids": teacher_input,    # 1D tensor
                    "teacher_attention_mask": teacher_mask, # 1D tensor
                    "resp_start": resp_start,
                    "resp_end": resp_end,
                })

        # Now we have all per-turn teacher prompts. Pad prompts (left) and responses (right)
        # separately, then concatenate. This ensures response tokens always occupy
        # input_ids[:, -max_resp_len:], matching what _forward_micro_batch expects:
        #   response_length = responses.size(-1)
        #   logits[:, -response_length-1 : -1, :]

        # Build teacher_valid_mask: marks which response positions have valid teacher log_probs
        response_length = responses.size(1)
        teacher_valid_mask = torch.zeros(batch_size, response_length, dtype=torch.long, device=device)

        # Handle case where no turns have context (all skipped)
        if len(turn_entries) == 0:
            print("[GRPO-SD] WARNING: No turns have teacher context in this batch. "
                  "Distillation loss will be zero.")
            # Return dummy tensors so downstream code doesn't break
            dummy_len = 2  # minimal sequence
            return {
                "teacher_input_ids": torch.zeros(1, dummy_len, dtype=torch.long, device=device),
                "teacher_attention_mask": torch.ones(1, dummy_len, dtype=torch.long, device=device),
                "teacher_position_ids": torch.arange(dummy_len, device=device).unsqueeze(0),
                "teacher_responses": torch.zeros(1, 1, dtype=torch.long, device=device),
                "turn_info": [],
                "teacher_valid_mask": teacher_valid_mask,
            }

        all_teacher_prompts = []
        all_teacher_prompt_masks = []
        all_resp_tokens = []  # per-turn response tokens
        turn_info = []

        for entry in turn_entries:
            i = entry["sample_idx"]
            rs = entry["resp_start"]
            re_raw = entry["resp_end"]
            # Clamp resp_end to response tensor length (boundaries may exceed if
            # full_trajectory was truncated to config.response_length during rollout)
            re_clamped = min(re_raw, response_length)
            if re_clamped <= rs:
                # Entire turn was truncated away, skip
                continue
            resp_k = responses[i, rs:re_clamped]  # turn k's model tokens from response tensor

            all_teacher_prompts.append(entry["teacher_input_ids"])
            all_teacher_prompt_masks.append(entry["teacher_attention_mask"])
            all_resp_tokens.append(resp_k)
            turn_info.append({
                "sample_idx": i,
                "turn_idx": entry["turn_idx"],
                "resp_start": rs,
                "resp_end": re_clamped,
                "teacher_prompt_len": len(entry["teacher_input_ids"]),
                "resp_len": re_clamped - rs,
            })
            # Mark these response positions as having valid teacher context
            teacher_valid_mask[i, rs:re_clamped] = 1

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        # Left-pad teacher prompts to max_teacher_prompt_len
        max_teacher_prompt_len = max(len(p) for p in all_teacher_prompts)
        padded_prompts = []
        padded_prompt_masks = []
        for p, m in zip(all_teacher_prompts, all_teacher_prompt_masks):
            pad_len = max_teacher_prompt_len - len(p)
            padded_prompts.append(torch.cat([
                torch.full((pad_len,), pad_id, dtype=p.dtype, device=device),
                p.to(device)
            ]))
            padded_prompt_masks.append(torch.cat([
                torch.zeros(pad_len, dtype=m.dtype, device=device),
                m.to(device)
            ]))

        # Right-pad responses to max_resp_len
        max_resp_len = max(len(r) for r in all_resp_tokens)
        padded_resps = []
        padded_resp_masks = []
        for r in all_resp_tokens:
            pad_len = max_resp_len - len(r)
            padded_resps.append(torch.cat([
                r.to(device),
                torch.full((pad_len,), pad_id, dtype=r.dtype, device=device),
            ]))
            padded_resp_masks.append(torch.cat([
                torch.ones(len(r), dtype=torch.long, device=device),
                torch.zeros(pad_len, dtype=torch.long, device=device),
            ]))

        # Concatenate: [left-padded prompt | right-padded response]
        # This ensures input_ids[:, -max_resp_len:] == response tokens
        teacher_prompts_t = torch.stack(padded_prompts)       # [total_turns, max_teacher_prompt_len]
        teacher_resps_t = torch.stack(padded_resps)           # [total_turns, max_resp_len]
        teacher_prompt_masks_t = torch.stack(padded_prompt_masks)
        teacher_resp_masks_t = torch.stack(padded_resp_masks)

        teacher_input_ids = torch.cat([teacher_prompts_t, teacher_resps_t], dim=1)           # [total_turns, max_teacher_prompt_len + max_resp_len]
        teacher_attention_mask = torch.cat([teacher_prompt_masks_t, teacher_resp_masks_t], dim=1)
        teacher_responses = teacher_resps_t                                                   # [total_turns, max_resp_len]
        teacher_position_ids = compute_position_id_with_mask(teacher_attention_mask)

        print(f"[GRPO-SD] Teacher batch: {teacher_input_ids.shape}, "
              f"prompt_pad={max_teacher_prompt_len}, resp_pad={max_resp_len}, "
              f"total_turns={len(turn_info)}")

        # ===== Debug: print per-turn teacher info for sample 0 =====
        try:
            dbg_sample = 0
            dbg_entries = [e for e in turn_info if e["sample_idx"] == dbg_sample]
            separator = "=" * 80
            print(f"\n{separator}")
            print(f"[GRPO-SD DEBUG] Sample #{dbg_sample} | {len(dbg_entries)} turns | "
                  f"Total teacher sequences in batch: {len(turn_info)}")
            print(separator)

            # Print student prompt
            student_prompt_ids = batch.batch["prompts"][dbg_sample]
            student_mask = batch.batch["attention_mask"][dbg_sample][:student_prompt_ids.size(0)]
            student_valid = student_prompt_ids[student_mask.bool()]
            student_prompt_text = self.tokenizer.decode(student_valid, skip_special_tokens=False)
            student_actual_len = int(student_mask.sum().item())
            print(f"\n{'─'*40} STUDENT PROMPT (tokens: {student_actual_len}) {'─'*40}")
            print(student_prompt_text)

            for flat_idx, entry in enumerate(turn_info):
                if entry["sample_idx"] != dbg_sample:
                    continue
                tidx = entry["turn_idx"]
                t_ids = teacher_input_ids[flat_idx]
                t_mask = teacher_attention_mask[flat_idx]
                t_valid = t_ids[t_mask.bool()]
                teacher_text = self.tokenizer.decode(t_valid, skip_special_tokens=False)
                t_prompt_len = entry["teacher_prompt_len"]
                t_resp_len = entry["resp_len"]
                print(f"\n{'─'*40} TURN {tidx+1} TEACHER (prompt: {t_prompt_len}, resp: {t_resp_len}) {'─'*40}")
                print(teacher_text)

            # Print full response
            resp_ids = responses[dbg_sample]
            resp_mask_dbg = batch.batch["attention_mask"][dbg_sample][prompt_len:]
            resp_valid = resp_ids[resp_mask_dbg.bool()]
            response_text = self.tokenizer.decode(resp_valid, skip_special_tokens=False)
            print(f"\n{'─'*40} FULL RESPONSE (tokens: {int(resp_mask_dbg.sum().item())}) {'─'*40}")
            print(response_text)

            print(f"\n{separator}\n")
        except Exception as e:
            print(f"[GRPO-SD DEBUG] Failed to print debug info: {e}")
            import traceback
            traceback.print_exc()
        # ===== End Debug =====

        return {
            "teacher_input_ids": teacher_input_ids,
            "teacher_attention_mask": teacher_attention_mask,
            "teacher_position_ids": teacher_position_ids,
            "teacher_responses": teacher_responses,
            "turn_info": turn_info,
            "teacher_valid_mask": teacher_valid_mask,
        }

    def _build_single_turn_teacher(self, sample_idx, batch, raw_prompt, tool_json, context_text,
                                    enable_thinking, max_teacher_len, device):
        """Build teacher prompt for a single turn (first turn or single-turn scenario).

        Returns: (teacher_token_ids, teacher_attention_mask) both 1D tensors.
        """
        import json

        if context_text:
            msgs = [dict(m) for m in raw_prompt]
            msgs[-1] = {
                "role": msgs[-1]["role"],
                "content": msgs[-1]["content"] + "\n\n" + context_text,
            }
        else:
            msgs = list(raw_prompt)

        # Parse tools
        tool = None
        if tool_json is not None:
            if isinstance(tool_json, str):
                tool = json.loads(tool_json)
            else:
                tool = tool_json

        if tool is not None:
            text = self.tokenizer.apply_chat_template(
                msgs, tools=tool,
                add_generation_prompt=True, tokenize=False,
                enable_thinking=enable_thinking,
            )
        else:
            text = self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False,
                enable_thinking=enable_thinking,
            )

        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=False,
                                truncation=True, max_length=max_teacher_len)
        return tokens["input_ids"][0].to(device), tokens["attention_mask"][0].to(device)

    def _build_multi_turn_teacher(self, sample_idx, batch, raw_prompt, tool_json, context_text,
                                   resp_start, enable_thinking, max_teacher_len, device):
        """Build teacher prompt for turn k>1.

        Teacher input at turn k = original_prompt_tokens + response_tokens[0:resp_start] + context_tokens

        The response_tokens[0:resp_start] includes all previous model outputs + tool responses.

        Returns: (teacher_token_ids, teacher_attention_mask) both 1D tensors.
        """
        import json

        # Get original prompt tokens (non-padded)
        prompts = batch.batch["prompts"][sample_idx]  # [prompt_len]
        prompt_mask = batch.batch["attention_mask"][sample_idx][:prompts.size(0)]
        prompt_valid = prompts[prompt_mask.bool()]  # actual prompt tokens

        # Get response tokens before this turn (includes previous model + tool tokens)
        prev_resp = batch.batch["responses"][sample_idx][:resp_start]

        # Build context part: apply chat template for context text only
        # We append it as raw tokens after the previous response
        if context_text:
            # Format as a user message containing the context, ending with assistant prompt
            context_formatted = f"<|im_start|>user\n{context_text}<|im_end|>\n<|im_start|>assistant\n"
            context_tokens = self.tokenizer.encode(context_formatted, add_special_tokens=False)
            context_tensor = torch.tensor(context_tokens, dtype=prompt_valid.dtype, device=device)
            teacher_prompt = torch.cat([prompt_valid.to(device), prev_resp.to(device), context_tensor])
        else:
            teacher_prompt = torch.cat([prompt_valid.to(device), prev_resp.to(device)])

        # Truncate if too long (keep right side to preserve latest context)
        if len(teacher_prompt) > max_teacher_len:
            print(f"[GRPO-SD WARNING] Teacher prompt for sample {sample_idx} truncated from {len(teacher_prompt)} to {max_teacher_len}")
            teacher_prompt = teacher_prompt[-max_teacher_len:]

        teacher_mask = torch.ones(len(teacher_prompt), dtype=torch.long, device=device)
        return teacher_prompt, teacher_mask

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            val_data_dir = self.config.trainer.get("validation_data_dir", None)
            if val_data_dir:
                json.dump(val_metrics,open(f'{val_data_dir}/metric_step_{self.global_steps}.json','w'))
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_inputs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "tools" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools")
                if "codes" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("codes")
                if "unsolved_set" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("unsolved_set")

                # GRPO_SD/PURE needs raw_prompt, tools, answer after rollout for teacher context
                _sd_saved_fields = {}
                if self.config.algorithm.adv_estimator in (AdvantageEstimator.GRPO_SD, AdvantageEstimator.PURE):
                    for k in ["raw_prompt", "tools", "answer"]:
                        if k in batch.non_tensor_batch:
                            _sd_saved_fields[k] = batch.non_tensor_batch[k].copy()

                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            self.async_rollout_manager.wake_up()
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                            self.async_rollout_manager.sleep()

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    # Restore saved fields for GRPO_SD before repeat
                    for k, v in _sd_saved_fields.items():
                        batch.non_tensor_batch[k] = v
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        # Check if we need student's top-k for distillation
                        sd_cfg_for_topk = self.config.actor_rollout_ref.actor.get("self_distillation", {})
                        distill_topk_for_old = sd_cfg_for_topk.get("distill_topk", None) \
                            if (self.config.algorithm.adv_estimator in (AdvantageEstimator.GRPO_SD, AdvantageEstimator.PURE)
                                and sd_cfg_for_topk.get("enabled", False)) else None
                        if distill_topk_for_old is not None:
                            distill_topk_for_old = int(distill_topk_for_old)
                            batch.meta_info["distill_topk"] = distill_topk_for_old
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        # Clean up meta_info
                        batch.meta_info.pop("distill_topk", None)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        # Extract student topk before popping
                        student_topk_logps_full = old_log_prob.batch.pop("student_topk_logps", None)
                        student_topk_indices_full = old_log_prob.batch.pop("student_topk_indices", None)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Self-distillation: build teacher context and compute teacher log_probs
                        if self.config.algorithm.adv_estimator in (AdvantageEstimator.GRPO_SD, AdvantageEstimator.PURE, AdvantageEstimator.GRPO_KD):
                            sd_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", {})
                            distillation_mode = sd_cfg.get("distillation_mode", "grpo_sd")
                            distill_topk = sd_cfg.get("distill_topk", None)
                            if distill_topk is not None:
                                distill_topk = int(distill_topk)
                            teacher_context_mode = sd_cfg.get("teacher_context_mode", "tool_and_answer")
                            # Multi-teacher candidates: support lookahead list
                            teacher_context_lookahead_list = sd_cfg.get("teacher_context_lookahead_list", None)
                            if teacher_context_lookahead_list is not None:
                                teacher_context_lookahead_list = [int(x) for x in teacher_context_lookahead_list]
                            else:
                                teacher_context_lookahead_list = [int(sd_cfg.get("teacher_context_lookahead", 1))]

                            response_length = batch.batch["responses"].size(1)
                            batch_size_local = batch.batch["responses"].size(0)
                            device = batch.batch["responses"].device

                            teacher_log_probs_list = []
                            teacher_valid_mask_list = []
                            turn_info = None  # will be set from first teacher

                            for _la_idx, _la in enumerate(teacher_context_lookahead_list):
                                with _timer(f"teacher_context_la{_la}", timing_raw):
                                    teacher_ctx = self._build_teacher_context(batch, teacher_context_mode=teacher_context_mode, teacher_context_lookahead=_la)
                                    _turn_info = teacher_ctx["turn_info"]
                                    _teacher_valid_mask = teacher_ctx["teacher_valid_mask"]
                                    if turn_info is None:
                                        turn_info = _turn_info

                                with _timer(f"teacher_logprob_la{_la}", timing_raw):
                                    if len(_turn_info) == 0:
                                        _teacher_log_probs = torch.zeros(
                                            batch_size_local, response_length,
                                            dtype=torch.float32, device=device
                                        )
                                        teacher_topk_logps = None
                                    else:
                                        from verl import DataProto as DP
                                        from tensordict import TensorDict as TD

                                        total_turns = teacher_ctx["teacher_input_ids"].size(0)

                                        has_student_topk = (student_topk_indices_full is not None
                                                            and distill_topk is not None)
                                        per_turn_topk_indices = None
                                        if has_student_topk:
                                            k = student_topk_indices_full.size(-1)
                                            max_resp_len = teacher_ctx["teacher_responses"].size(1)
                                            per_turn_topk_indices = torch.zeros(
                                                total_turns, max_resp_len, k,
                                                dtype=student_topk_indices_full.dtype,
                                                device=student_topk_indices_full.device,
                                            )
                                            for flat_idx, info in enumerate(_turn_info):
                                                si = info["sample_idx"]
                                                rs = info["resp_start"]
                                                rlen = info["resp_len"]
                                                per_turn_topk_indices[flat_idx, :rlen, :] = \
                                                    student_topk_indices_full[si, rs:rs+rlen, :]

                                        teacher_batch_dict = {
                                            "input_ids": teacher_ctx["teacher_input_ids"],
                                            "attention_mask": teacher_ctx["teacher_attention_mask"],
                                            "position_ids": teacher_ctx["teacher_position_ids"],
                                            "responses": teacher_ctx["teacher_responses"],
                                        }
                                        if per_turn_topk_indices is not None:
                                            teacher_batch_dict["ext_topk_indices"] = per_turn_topk_indices
                                        teacher_batch = TD(teacher_batch_dict, batch_size=total_turns)
                                        teacher_meta = {DataProtoConfig.auto_padding_key: True}
                                        if per_turn_topk_indices is not None:
                                            teacher_meta["ext_topk_indices"] = True
                                        elif distill_topk is not None:
                                            teacher_meta["distill_topk"] = distill_topk
                                        teacher_data = DP(batch=teacher_batch, meta_info=teacher_meta)

                                        teacher_log_prob_out = self.ref_policy_wg.compute_ref_log_prob(teacher_data)
                                        teacher_lp_per_turn = teacher_log_prob_out.batch["ref_log_prob"][:total_turns]

                                        # Extract topk (only for last/single teacher)
                                        has_topk = "ref_topk_logps" in teacher_log_prob_out.batch
                                        has_teacher_topk_indices = "ref_topk_indices" in teacher_log_prob_out.batch
                                        if has_topk:
                                            teacher_topk_lp_per_turn = teacher_log_prob_out.batch["ref_topk_logps"][:total_turns]
                                            if not has_student_topk:
                                                k = teacher_topk_lp_per_turn.size(-1)
                                        else:
                                            teacher_topk_lp_per_turn = None
                                        if has_teacher_topk_indices:
                                            teacher_topk_idx_per_turn = teacher_log_prob_out.batch["ref_topk_indices"][:total_turns]
                                        else:
                                            teacher_topk_idx_per_turn = None

                                        # Map per-turn log_probs to [bs, resp_len]
                                        _teacher_log_probs = torch.zeros(
                                            batch_size_local, response_length,
                                            dtype=teacher_lp_per_turn.dtype,
                                            device=teacher_lp_per_turn.device
                                        )
                                        if has_topk and _la_idx == len(teacher_context_lookahead_list) - 1:
                                            teacher_topk_logps = torch.zeros(
                                                batch_size_local, response_length, k,
                                                dtype=teacher_topk_lp_per_turn.dtype,
                                                device=teacher_topk_lp_per_turn.device
                                            )
                                        else:
                                            teacher_topk_logps = None
                                        if has_teacher_topk_indices and _la_idx == len(teacher_context_lookahead_list) - 1:
                                            teacher_topk_indices = torch.zeros(
                                                batch_size_local, response_length, k,
                                                dtype=teacher_topk_idx_per_turn.dtype,
                                                device=teacher_topk_idx_per_turn.device
                                            )
                                        else:
                                            teacher_topk_indices = None

                                        for flat_idx, info in enumerate(_turn_info):
                                            si = info["sample_idx"]
                                            rs = info["resp_start"]
                                            resp_end = info["resp_end"]
                                            rlen = info["resp_len"]
                                            _teacher_log_probs[si, rs:resp_end] = teacher_lp_per_turn[flat_idx, :rlen]
                                            if teacher_topk_logps is not None:
                                                teacher_topk_logps[si, rs:resp_end, :] = teacher_topk_lp_per_turn[flat_idx, :rlen, :]
                                            if teacher_topk_indices is not None:
                                                teacher_topk_indices[si, rs:resp_end, :] = teacher_topk_idx_per_turn[flat_idx, :rlen, :]

                                teacher_log_probs_list.append(_teacher_log_probs)
                                teacher_valid_mask_list.append(_teacher_valid_mask)

                            # Store teacher log_probs: [N, bs, rl] for ensemble, [bs, rl] for single
                            if len(teacher_log_probs_list) == 1:
                                batch.batch["teacher_log_probs"] = teacher_log_probs_list[0]
                                batch.batch["teacher_valid_mask"] = teacher_valid_mask_list[0]
                                teacher_valid_mask = teacher_valid_mask_list[0]
                            else:
                                # Multi-teacher: [N, bs, rl] cannot be stored in TensorDict (batch_size mismatch)
                                # Store stacked tensors in meta_info instead
                                batch.meta_info["teacher_log_probs_stacked"] = torch.stack(teacher_log_probs_list, dim=0)
                                batch.meta_info["teacher_valid_mask_stacked"] = torch.stack(teacher_valid_mask_list, dim=0)
                                # Also store union mask in batch for downstream compatibility
                                teacher_valid_mask = (torch.stack(teacher_valid_mask_list, dim=0).sum(dim=0) > 0).float()
                                batch.batch["teacher_valid_mask"] = teacher_valid_mask
                                # Store first teacher's log_probs as placeholder in batch (2D, compatible with TensorDict)
                                batch.batch["teacher_log_probs"] = teacher_log_probs_list[0]
                            if teacher_topk_logps is not None:
                                batch.batch["teacher_topk_logps"] = teacher_topk_logps
                            if teacher_topk_indices is not None:
                                batch.batch["teacher_topk_indices"] = teacher_topk_indices
                            if student_topk_indices_full is not None:
                                batch.batch["student_topk_indices"] = student_topk_indices_full
                            if student_topk_logps_full is not None:
                                batch.batch["student_topk_logps"] = student_topk_logps_full

                            # Stats
                            n_valid_samples = int((teacher_valid_mask.sum(dim=1) > 0).sum().item())
                            response_mask_for_stats = batch.batch.get("response_mask", batch.batch["attention_mask"][:, -response_length:])
                            total_response_tokens = float(response_mask_for_stats.sum().item())
                            teacher_valid_tokens = float(teacher_valid_mask.sum().item())
                            teacher_valid_ratio = teacher_valid_tokens / max(total_response_tokens, 1.0)

                            n_teachers = len(teacher_context_lookahead_list)
                            print(f"[GRPO-SD] Teacher candidates ({n_teachers} teachers, LA={teacher_context_lookahead_list}; majority sign then strongest gap): "
                                  f"{len(turn_info)} turns from {n_valid_samples}/{batch_size_local} samples, "
                                  f"teacher_valid_ratio={teacher_valid_ratio:.3f}")

                            metrics["grpo_sd/total_turns_with_context"] = len(turn_info)
                            metrics["grpo_sd/valid_samples"] = n_valid_samples
                            metrics["grpo_sd/valid_sample_ratio"] = n_valid_samples / max(batch_size_local, 1)
                            metrics["grpo_sd/teacher_valid_token_ratio"] = teacher_valid_ratio
                            metrics["grpo_sd/n_teachers"] = n_teachers

                            # Pass sd_config and turn_info to actor
                            sd_lambda = float(sd_cfg.get("grpo_sd_lambda", 0.5))
                            sd_eps_w = float(sd_cfg.get("grpo_sd_eps_w", 0.5))
                            sd_alpha = float(sd_cfg.get("alpha", 0.5))
                            batch.meta_info["sd_config"] = {
                                "grpo_sd_lambda": sd_lambda,
                                "grpo_sd_eps_w": sd_eps_w,
                                "distillation_mode": distillation_mode,
                                "alpha": sd_alpha,
                                "distill_topk": int(sd_cfg.get("distill_topk", 20)) if sd_cfg.get("distill_topk", None) is not None else None,
                                "turn_level_credit": bool(sd_cfg.get("turn_level_credit", False)),
                                "within_turn_normalize": bool(sd_cfg.get("within_turn_normalize", False)),
                                "credit_confidence_threshold": float(sd_cfg.get("credit_confidence_threshold", 0.0)),
                                "concordance_modulation": bool(sd_cfg.get("concordance_modulation", False)),
                                "concordance_floor": float(sd_cfg.get("concordance_floor", 0.1)),
                                "kd_coef": float(sd_cfg.get("kd_coef", 0.1)),
                                "kd_positive_only": bool(sd_cfg.get("kd_positive_only", True)),
                                "turn_level_delta_agg": bool(sd_cfg.get("turn_level_delta_agg", False)),
                                "ensemble_tau": float(sd_cfg.get("ensemble_tau", 0.5)),
                                "sd_turn_modulation": str(sd_cfg.get("sd_turn_modulation", "full")),
                                "delta_group_normalize": bool(sd_cfg.get("delta_group_normalize", False)),
                                "modulation_fn": str(sd_cfg.get("modulation_fn", "exp")),
                                "modulation_temp": float(sd_cfg.get("modulation_temp", 1.0)),
                            }
                            batch.meta_info["turn_info"] = turn_info

                            # Log SD hyperparameters (numeric only, compatible with all backends)
                            metrics["grpo_sd/alpha"] = sd_alpha
                            metrics["grpo_sd/lambda"] = sd_lambda
                            metrics["grpo_sd/eps_w"] = sd_eps_w
                            metrics["grpo_sd/teacher_update_rate"] = sd_cfg.get("teacher_update_rate", 0.01)
                            metrics["grpo_sd/concordance_modulation"] = 1.0 if bool(sd_cfg.get("concordance_modulation", False)) else 0.0
                            metrics["grpo_sd/concordance_floor"] = float(sd_cfg.get("concordance_floor", 0.1))
                            metrics["grpo_sd/delta_group_normalize"] = 1.0 if bool(sd_cfg.get("delta_group_normalize", False)) else 0.0
                            metrics["grpo_sd/modulation_temp"] = float(sd_cfg.get("modulation_temp", 1.0))

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                        )

                        # Log GRPO-SD advantage statistics
                        if self.config.algorithm.adv_estimator in (AdvantageEstimator.GRPO_SD, AdvantageEstimator.PURE, AdvantageEstimator.GRPO_KD):
                            adv = batch.batch["advantages"]
                            resp_mask = batch.batch["response_mask"]
                            valid_adv = adv[resp_mask.bool()]
                            if valid_adv.numel() > 0:
                                metrics["grpo_sd/advantage_mean"] = valid_adv.mean().item()
                                metrics["grpo_sd/advantage_std"] = valid_adv.std().item()
                                metrics["grpo_sd/advantage_abs_mean"] = valid_adv.abs().mean().item()
                            # Compute delta_t stats from teacher/student logprobs
                            if "teacher_log_probs" in batch.batch and "old_log_probs" in batch.batch:
                                t_lp = batch.batch["teacher_log_probs"]
                                t_valid_mask = batch.batch.get("teacher_valid_mask", resp_mask)
                                # Handle ensemble case: use mean across teachers for stats
                                if t_lp.dim() == 3:
                                    t_lp = t_lp.mean(dim=0)
                                if t_valid_mask.dim() == 3:
                                    t_valid_mask = (t_valid_mask.sum(dim=0) > 0).float()
                                combined_mask = (resp_mask * t_valid_mask).bool()
                                if combined_mask.any():
                                    delta_t = (t_lp - batch.batch["old_log_probs"])[combined_mask]
                                    metrics["grpo_sd/delta_t_mean"] = delta_t.mean().item()
                                    metrics["grpo_sd/delta_t_std"] = delta_t.std().item()
                                    metrics["grpo_sd/delta_t_abs_mean"] = delta_t.abs().mean().item()
                            # Log normalized delta_t stats (after within-turn norm + confidence gating)
                            if "delta_t_metrics" in batch.meta_info:
                                metrics.update(batch.meta_info["delta_t_metrics"])

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                        # EMA update teacher (ref model) for self-distillation
                        if self.config.algorithm.adv_estimator in (AdvantageEstimator.GRPO_SD, AdvantageEstimator.PURE, AdvantageEstimator.GRPO_KD):
                            sd_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", {})
                            if sd_cfg.get("enabled", False) and sd_cfg.get("teacher_update_rate", 0.01) > 0:
                                with _timer("update_ref_ema", timing_raw):
                                    self.ref_policy_wg.update_ref_ema()

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            # Collect extra fields for detailed debugging
                            extra = {}
                            ntb = batch.non_tensor_batch
                            if "answer" in ntb:
                                extra["answer"] = [str(a) for a in ntb["answer"]]
                            if "tool_interactions" in ntb:
                                extra["tool_interactions"] = [
                                    ti if ti is not None else [] for ti in ntb["tool_interactions"]
                                ]
                            if "turn_boundaries" in ntb:
                                extra["turn_boundaries"] = [
                                    tb if tb is not None else [] for tb in ntb["turn_boundaries"]
                                ]
                            if "raw_prompt" in ntb:
                                extra["raw_prompt"] = [
                                    rp if isinstance(rp, (str, list)) else str(rp)
                                    for rp in ntb["raw_prompt"]
                                ]
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                                extra_fields=extra,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                        # save checkpoint only if solve_rate improves
                        if self.config.trainer.get("save_best_only", False) and "solve_rate" in val_metrics:
                            if not hasattr(self, "_best_solve_rate"):
                                self._best_solve_rate = -1.0
                            if val_metrics["solve_rate"] > self._best_solve_rate:
                                print(f"[Best checkpoint] solve_rate improved: {self._best_solve_rate:.4f} -> {val_metrics['solve_rate']:.4f}, saving...")
                                self._best_solve_rate = val_metrics["solve_rate"]
                                with _timer("save_checkpoint", timing_raw):
                                    self._save_checkpoint()
                            else:
                                print(f"[Skip save] solve_rate {val_metrics['solve_rate']:.4f} <= best {self._best_solve_rate:.4f}")
                        elif self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()
                    elif self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
