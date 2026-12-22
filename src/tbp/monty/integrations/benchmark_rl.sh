#!/bin/bash
# benchmark_rl.sh — Baseline vs RL navigation
#
# Usage:
#   cd tbp.monty
#   conda activate tbp.monty
#   bash src/tbp/monty/integrations/hybrid_rl/benchmark_rl.sh

set -e

echo "=== Baseline: JumpToGoal (closed objects) ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[master_chef_can,cracker_box]" \
    experiment.config.logging.run_name=baseline_closed

echo ""
echo "=== RL Navigation (closed objects) ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl

echo ""
echo "=== Baseline: JumpToGoal (hollow objects) ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[mug,bowl]" \
    experiment.config.logging.run_name=baseline_hollow

echo ""
echo "=== RL Navigation (hollow objects) ==="
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    "experiment.config.eval_env_interface_args.object_names=[mug,bowl]" \
    experiment.config.logging.run_name=surf_agent_2obj_eval_mujoco_rl_hollow

echo ""
echo "=== Done ==="
echo "Results in ~/tbp/results/monty/projects/"
echo "Compare eval_stats.csv files across runs."
