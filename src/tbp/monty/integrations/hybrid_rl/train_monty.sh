#!/bin/bash
# train_monty.sh — Pretrain Monty object models for RL benchmark
#
# Creates pretrained models for both object pairs.
# Run once before benchmark_rl.sh.
#
# Usage:
#   cd tbp.monty
#   conda activate tbp.monty.hybrid_rl
#   bash src/tbp/monty/integrations/hybrid_rl/train_monty.sh

set -e

echo "=== Train: closed objects (master_chef_can vs cracker_box) ==="
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco \
    "experiment.config.train_env_interface_args.object_names=[master_chef_can,cracker_box]" \
    experiment.config.logging.run_name=surf_agent_1lm_2obj_train_mujoco_closed

echo ""
echo "=== Train: hollow objects (mug vs bowl) ==="
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco \
    "experiment.config.train_env_interface_args.object_names=[mug,bowl]" \
    experiment.config.logging.run_name=surf_agent_1lm_2obj_train_mujoco_hollow

echo ""
echo "=== Done ==="
echo "Pretrained models:"
echo "  Closed: ~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_closed/pretrained/"
echo "  Hollow: ~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_hollow/pretrained/"
echo ""
echo "Next: bash src/tbp/monty/integrations/hybrid_rl/benchmark_rl.sh"
