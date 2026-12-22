#!/bin/bash

# Train 4 objects
#python run.py experiment=tutorial/surf_agent_2obj_train_mujoco \
#    "experiment.config.train_env_interface_args.object_names=[master_chef_can,cracker_box,mug,bowl]" \
#    experiment.config.logging.run_name=surf_agent_4obj_train

# Baseline
#python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
#    experiment.config.show_sensor_output=false \
#    experiment.config.n_eval_epochs=5 \
#    experiment.config.max_eval_steps=50 \
#    "experiment.config.eval_env_interface_args.object_names=[master_chef_can,cracker_box,mug,bowl]" \
#    experiment.config.model_name_or_path=$HOME/tbp/results/monty/projects/surf_agent_4obj_train/pretrained \
#    experiment.config.logging.run_name=baseline_4obj

# RL
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    "experiment.config.eval_env_interface_args.object_names=[master_chef_can,cracker_box,mug,bowl]" \
    experiment.config.model_name_or_path=$HOME/tbp/results/monty/projects/surf_agent_4obj_train/pretrained \
    experiment.config.logging.run_name=rl_4obj

# Compare
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_4obj \
    --rl ~/tbp/results/monty/projects/rl_4obj
