#!/bin/bash
# benchmark_rl.sh — Baseline vs RL navigation
#
# Usage:
#   cd tbp.monty
#   conda activate tbp.monty
#   bash src/tbp/monty/integrations/hybrid_rl/benchmark_rl.sh

set -e

PRETRAINED_CLOSED=~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_closed/pretrained
PRETRAINED_HOLLOW=~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_hollow/pretrained

# ═══ Closed objects (master_chef_can vs cracker_box) ═══

echo "=== Baseline: closed ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[master_chef_can,cracker_box]" \
    experiment.config.model_name_or_path=$PRETRAINED_CLOSED \
    experiment.config.logging.run_name=baseline_closed

echo "=== RL: closed ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    experiment.config.model_name_or_path=$PRETRAINED_CLOSED \
    experiment.config.logging.run_name=rl_closed

echo "=== Compare: closed ==="
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_closed \
    --rl ~/tbp/results/monty/projects/rl_closed \
    --output ~/tbp/results/monty/projects/comparisons/closed

# ═══ Hollow objects (mug vs bowl) ═══

echo "=== Baseline: hollow ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[mug,bowl]" \
    experiment.config.model_name_or_path=$PRETRAINED_HOLLOW \
    experiment.config.logging.run_name=baseline_hollow

echo "=== RL: hollow ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    "experiment.config.eval_env_interface_args.object_names=[mug,bowl]" \
    experiment.config.model_name_or_path=$PRETRAINED_HOLLOW \
    experiment.config.logging.run_name=rl_hollow

echo "=== Compare: hollow ==="
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_hollow \
    --rl ~/tbp/results/monty/projects/rl_hollow \
    --output ~/tbp/results/monty/projects/comparisons/hollow

echo "=== Done ==="
echo "Results:"
echo "  Closed: ~/tbp/results/monty/projects/comparisons/closed/"
echo "  Hollow: ~/tbp/results/monty/projects/comparisons/hollow/"
