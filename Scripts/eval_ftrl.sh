#!/usr/bin/env bash
# TurnSight: Turn-Level Hindsight Self-Distillation for TIR
# Usage: bash run.sh

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-./models/}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RAY_ADDRESS="${RAY_ADDRESS:-http://localhost:8265}"
DUMP_BASE="${DUMP_BASE:-${PROJECT_ROOT}/outputs}"
LOGGER_BACKENDS="${LOGGER_BACKENDS:-['console','wandb']}"

# TurnSight hyperparameters (paper defaults).
GRPO_SD_LAMBDA="${GRPO_SD_LAMBDA:-0.5}"
GRPO_SD_EPS_W="${GRPO_SD_EPS_W:-0.5}"

EXP_NAME="TurnSight-8B-LA1_2_3-lambda${GRPO_SD_LAMBDA}-eps${GRPO_SD_EPS_W}-tool-only"

ray job submit --address="${RAY_ADDRESS}" \
    --no-wait --runtime-env="${SCRIPT_DIR}/config/runtime_env.yaml" \
    --working-dir "${PROJECT_ROOT}" \
    -- "${PYTHON_BIN}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo_sd \
    data.train_files=Data/train.parquet \
    data.val_files=Data/test.parquet \
    data.train_batch_size=32 \
    data.val_batch_size=256 \
    data.max_prompt_length=10000 \
    data.max_response_length=13000 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.prompt_key=messages \
    data.system_style=Qwen3 \
    data.enable_thinking=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=23000 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    +actor_rollout_ref.actor.self_distillation.enabled=True \
    +actor_rollout_ref.actor.self_distillation.distillation_mode=grpo_sd \
    +actor_rollout_ref.actor.self_distillation.distill_topk=20 \
    +actor_rollout_ref.actor.self_distillation.teacher_update_rate=0 \
    +actor_rollout_ref.actor.self_distillation.grpo_sd_lambda=${GRPO_SD_LAMBDA} \
    +actor_rollout_ref.actor.self_distillation.grpo_sd_eps_w=${GRPO_SD_EPS_W} \
    +actor_rollout_ref.actor.self_distillation.teacher_context_mode=tool_only \
    "+actor_rollout_ref.actor.self_distillation.teacher_context_lookahead_list=[1,2,3]" \
    +actor_rollout_ref.actor.self_distillation.turn_level_delta_agg=True \
    +actor_rollout_ref.actor.self_distillation.delta_group_normalize=True \
    +actor_rollout_ref.actor.self_distillation.modulation_fn=tanh \
    +actor_rollout_ref.actor.self_distillation.modulation_temp=1.0 \
    +actor_rollout_ref.actor.self_distillation.sd_turn_modulation=full \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.reward_manager=tool \
    custom_reward_function.path=Code/verl/utils/reward_score/tool.py \
    custom_reward_function.name=compute_process_KM \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger="${LOGGER_BACKENDS}" \
    trainer.project_name=TurnSight \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.val_before_train=True \
    +trainer.val_only=True \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE:-8}" \
    trainer.nnodes="${NNODES:-1}" \
    trainer.save_freq=-1 \
    trainer.default_local_dir="${DUMP_BASE}/checkpoints/${EXP_NAME}" \
    trainer.max_actor_ckpt_to_keep=1 \
    +trainer.save_best_only=True \
    trainer.test_freq=5 \
    trainer.total_epochs=3 \
    trainer.rollout_data_dir="${DUMP_BASE}/rollout/${EXP_NAME}" \
    trainer.validation_data_dir="${DUMP_BASE}/validation/${EXP_NAME}"
