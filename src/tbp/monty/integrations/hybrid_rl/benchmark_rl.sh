#!/bin/bash
# benchmark_rl.sh — Baseline vs RL navigation
#
# Usage:
#   cd tbp.monty
#   conda activate tbp.monty
#   bash src/tbp/monty/integrations/hybrid_rl/benchmark_rl.sh

# Train 10 objects
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco \
    "experiment.config.train_env_interface_args.object_names=[plum,apple,pudding_box,tomato_soup_can,a_cups,banana,master_chef_can,cracker_box,mug,bowl]" \
    experiment.config.logging.run_name=surf_agent_10obj_train

# Baseline
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[plum,apple,pudding_box,tomato_soup_can,a_cups,banana,master_chef_can,cracker_box,mug,bowl]" \
    experiment.config.model_name_or_path=$HOME/tbp/results/monty/projects/surf_agent_10obj_train/pretrained \
    experiment.config.logging.run_name=baseline_10_10obj

# RL
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    "experiment.config.eval_env_interface_args.object_names=[plum,apple,pudding_box,tomato_soup_can,a_cups,banana,master_chef_can,cracker_box,mug,bowl]" \
    experiment.config.model_name_or_path=$HOME/tbp/results/monty/projects/surf_agent_10obj_train/pretrained \
    experiment.config.logging.run_name=rl_10_10obj


# Compare
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_10_10obj \
    --rl ~/tbp/results/monty/projects/rl_10_10obj
