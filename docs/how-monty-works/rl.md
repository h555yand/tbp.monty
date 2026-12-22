# RL Navigation in Monty (Hybrid RL integration)

This page explains how the Hybrid RL navigation integration works with [hybrid RL library](https://github.com/h555yand/hybrid_rl/tree/monty) as an external module.
It also shows how to run the YCB MuJoCo benchmark.

## Background

The Thousand Brains Project's **Monty** system recognizes objects by accumulating evidence for hypotheses (object identity × pose) as a sensor agent explores object surfaces. The standard approach uses **teleportation** (`JumpToGoalState`) to instantly move the agent to target points selected by the Goal State Generator (GSG). We replaced teleportation with our RL surface navigation system, preserving Monty's recognition pipeline while adding biologically plausible movement.


## Integration Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MONTY RECOGNITION LOOP                     │
│                                                               │
│  ┌──────────┐   ┌──────────┐   ┌────────────┐   ┌────────┐ │
│  │ Evidence  │──▶│   GSG    │──▶│ RL Policy  │──▶│Sensors │ │
│  │ GraphLM   │   │ Goal Gen │   │ Selector   │   │(patch) │──┘
│  │ (evidence │◀──│(discrim. │   │            │   └────────┘
│  │  update)  │   │ points)  │   │            │
│  └──────────┘   └──────────┘   └─────┬──────┘
│       ▲                              │
│       │                              ▼
│       │                     ┌────────────────┐
│       │                     │  RLGoalPolicy  │
│       │                     │  ┌───────────┐ │
│       │                     │  │RL Surface │ │
│       │                     │  │Controller │ │
│       │                     │  │(Q+SAC)    │ │
│       │                     │  └───────────┘ │
│       │                     │  ┌───────────┐ │
│       └─────────────────────│  │ MuJoCo    │ │
│        intermediate obs     │  │ Adapter   │ │
│                             │  └───────────┘ │
│                             └────────────────┘
└─────────────────────────────────────────────────────────────┘
```

## What changes vs baseline

**Baseline Monty** uses `JumpToGoal` (teleportation). The sensor jumps to each goal pose.

**RL integration** replaces teleportation with navigation. The agent moves on the object surface to the same goal pose.

Optionally, we enable **directed exploration**. During navigation we send intermediate observations to the Learning Module.

## How RL is wired in

The RL policy is configured via standard Monty Hydra YAML configs and a custom experiment class.

### Key components

| File | Role |
|---|---|
| `rl_experiment.py` (`MontyRLExperiment`) | Custom experiment class. Creates `MuJoCoEnvAdapter` after environment init and wires it to `RLGoalPolicy`. Loads SAC models. |
| `rl_goal_policy.py` (`RLGoalPolicy`) | Runs one navigation episode to a single Monty goal. Auto-downloads RL models if needed. |
| `rl_policy_selector.py` (`RLPolicySelector`) | Routes GSG goals to RL, keeps the default `SurfacePolicy` as fallback. |
| `mujoco_env_adapter.py` (`MuJoCoEnvAdapter`) | Exposes geometric signals needed by `hybrid_rl` from the shared MuJoCo sim. |
| `model_downloader.py` | Downloads base pretrained models (Q-store, SAC). Supports adapt checkpoints. |

### YAML configs

| Config | Purpose |
|---|---|
| `conf/experiment/tutorial/surf_agent_2obj_eval_mujoco_rl.yaml` | RL eval experiment (objects, epochs, pretrained model path) |
| `conf/monty/motor_system_config/surface_rl_goal.yaml` | Motor system with RL policy selector |
| `conf/monty/motor_system_config/policy_selector/rl_policy_selector.yaml` | `RLPolicySelector` with inline `RLGoalPolicy` + `SurfacePolicy` configs |

### Deferred wiring

`RLGoalPolicy` needs a reference to the live MuJoCo environment (for the adapter), which does not exist at Hydra instantiation time. The solution:

1. **Hydra instantiate** — creates `RLGoalPolicy` without adapter. Controller and manager are loaded in `__init__` (models auto-downloaded if needed).
2. **`MontyRLExperiment.setup_experiment()`** — after environment is created, calls `_wire_rl_adapter()` to connect the adapter, experiment ref, and SAC model.

---

## Setup (conda env)

Create the environment:

```bash
conda env create -f environment.yml --solver=libmamba
conda activate tbp.monty.hybrid_rl
pip install numpy==1.23.5
```

Update only `hybrid_rl`:

```bash
pip install --upgrade --force-reinstall --no-deps \
  "hybrid_rl @ git+https://github.com/h555yand/hybrid_rl.git@monty"
```

YCB MuJoCo assets are expected at:

```
~/tbp/data/mujoco/objects/ycb
```

---

## Step 1: Train Monty (pretrain object models)

Training builds Monty's graph memory for the object pair. This is **not** RL training — it is standard Monty pretraining.

### Set the training object pair

Edit `src/tbp/monty/conf/env_interface/tutorial_train_2obj_predefined.yaml`:

```yaml
# @package experiment.config

do_train: true
train_env_interface_args:
  object_names:
    - master_chef_can
    - cracker_box
```

For hollow objects use `mug` and `bowl`.

### Set a unique run name

Edit `src/tbp/monty/conf/experiment/tutorial/surf_agent_2obj_train_mujoco.yaml`:

```yaml
experiment:
  config:
    logging:
      run_name: surf_agent_1lm_2obj_train_mujoco_closed
```

Use a **different `run_name` per object pair** to avoid overwriting.

### Run training

```bash
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco
```

Output:
```
~/tbp/results/monty/projects/<run_name>/pretrained/
```

---

## Step 2: Run evaluation

### Baseline (teleportation)

```bash
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco \
    experiment.config.show_sensor_output=false \
    experiment.config.n_eval_epochs=5 \
    experiment.config.max_eval_steps=50 \
    "experiment.config.eval_env_interface_args.object_names=[master_chef_can,cracker_box]" \
    experiment.config.logging.run_name=baseline_closed
```

### RL navigation + directed exploration

```bash
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl
```

Objects and pretrained model path are set in the experiment YAML:

```yaml
# conf/experiment/tutorial/surf_agent_2obj_eval_mujoco_rl.yaml
experiment:
  config:
    eval_env_interface_args:
      object_names:
        - master_chef_can
        - cracker_box
    model_name_or_path: ${path.expanduser:"~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_closed/pretrained"}
    logging:
      run_name: surf_agent_2obj_eval_mujoco_rl
```

To evaluate **different objects**, change `object_names` and `model_name_or_path` in the YAML, or override via command line:

```bash
python run.py experiment=tutorial/surf_agent_2obj_eval_mujoco_rl \
    "experiment.config.eval_env_interface_args.object_names=[mug,bowl]" \
    "experiment.config.model_name_or_path=~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_hollow/pretrained" \
    experiment.config.logging.run_name=rl_hollow
```

---

## Step 3: Compare results

```bash
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_closed \
    --rl ~/tbp/results/monty/projects/surf_agent_2obj_eval_mujoco_rl
```
---

## Results examples

We compare Monty recognition with teleportation against Monty with adaptive navigation and directed exploration.  
We run 10 episodes per configuration on two YCB object pairs: a closed pair (master_chef_can vs cracker_box) and a hollow pair (mug vs bowl).
We use pretrained Q and SAC models, which were trained on trimesh objects: cube, sphere, cylinder, vase. We set `force_heuristic: false`.

| Configuration | Accuracy | Match Steps | Total Steps | Goals | Evidence |
|---|---:|---:|---:|---:|---:|
| **Closed (master_chef_can vs cracker_box)** |  |  |  |  |  |
| Baseline (teleport) | 9/10 (90%) | 34.1 | 151.4 | 4.8 | 28.6 |
| Adaptive nav. + directed expl. | 10/10 (100%) | 28.8 | 158.0 | 2.4 | 26.4 |
| **Hollow (mug vs bowl)** |  |  |  |  |  |
| Baseline (teleport) | 9/10 (90%) | 34.3 | 137.7 | 4.4 | 40.1 |
| Adaptive nav. + directed expl. | 9/10 (90%) | 31.5 | 169.9 | 1.8 | 36.2 |

*Monty recognition with teleportation versus adaptive navigation. Navigation increases accuracy and reduces hypothesis-testing goals and matching steps.*

Adaptive navigation with directed exploration increases accuracy for the closed pair (+10%) and achieves the same accuracy for the hollow pair.  
It reduces the number of hypothesis-testing goals per episode (closed: -50%, hollow: -60%) and reduces the number of matching steps (closed: -15%, hollow: -8%).  
Evidence is slightly lower (closed: -8%, hollow: -10%).  
Total steps increase (closed: +4%, hollow: +23%), which is expected when replacing teleportation with realistic movement.

In this benchmark, the adaptive controller mainly uses SAC/Blend on the closed pair (about 80% SAC and 20% Blend steps).  
On the hollow pair, it uses SAC for most steps (about 90%) and falls back to heuristics for the rest (about 10%).  
The mug/bowl case is harder for navigation, so Q confidence is lower and SAC is not proven in all episodes, which increases heuristic fallback.


## Full benchmark script

Before running, ensure pretrained Monty models exist for each object pair.
Both baseline and RL use the **same** pretrained model (same object pair, same training run).

Prerequisites:
```
~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_closed/pretrained/   # for master_chef_can + cracker_box
~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_hollow/pretrained/   # for mug + bowl
```

See [Step 1: Train Monty](#step-1-train-monty-pretrain-object-models) to create these.

```bash
#!/bin/bash
# benchmark_rl.sh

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
```

---

## Configuration reference

### RL policy settings

Set in `conf/monty/motor_system_config/policy_selector/rl_policy_selector.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `model_path` | `""` | Q-store path. Empty = auto-download. |
| `max_nav_steps` | `500` | Max steps per navigation episode. |
| `rl_config.observe_every_n_steps` | `5` | `0` = no directed exploration. `>0` = enabled (adaptive trigger). |
| `rl_config.force_heuristic` | `false` | Force heuristic-only navigation (no Q/SAC). |
| `rl_config.visualise` | `video` | `null` / `text` / `pictures` / `video` |
| `rl_config.save_every_n_episodes` | `10` | Adapt checkpoint frequency. |

### Directed exploration

With navigation, reaching a goal takes multiple steps. We use these steps for directed exploration by sending intermediate observations to Monty's Learning Module.

Trigger rules (adaptive, in `_should_observe()`):
- Large change in surface normal (new face / edge)
- Large change in curvature
- Distance-adaptive interval: sparse far from the goal, dense near the goal
- Quality filters: skip off-object or low-quality readings

Setting `observe_every_n_steps: 0` disables directed exploration.
Setting `observe_every_n_steps: >0` enables it (the actual trigger is adaptive, not fixed interval).

### Force heuristic mode

Setting `force_heuristic: true`:
- The Hybrid RL controller still runs inside Monty.
- The arbitrator always selects the **heuristic** action source.
- Learned parts (Q-store, SAC) are not used for action choice.

Useful for:
- Testing system-level effects without dependency on trained RL models.
- Stable baseline navigation on any objects.

---

## Where to find results

### Monty results

```
~/tbp/results/monty/projects/<run_name>/
├── eval_stats.csv          # Per-episode metrics (Monty format)
├── 0/                      # Epoch 0 model checkpoint
│   ├── model.pt
│   └── exp_state_dict.pt
└── ...
```

Key `eval_stats.csv` columns:
- `primary_performance` — `correct`, `incorrect`, `no_match`, `time_out`
- `monty_matching_steps` — LM-processed steps
- `monty_steps` — total episode steps
- `goal_states_attempted` — GSG goals requested
- `highest_evidence` — evidence for best hypothesis

### RL navigation logs

```
~/tbp/results/monty/projects/monty_integration_logs/
├── episode_log.json        # Per-navigation-episode summary
├── adaptive_log_<N>.json   # Arbitrator stats (every N episodes)
└── <episode>/              # Per-episode action traces and visualizations
    └── actions.txt
```
Note: This folder is **cleared at start** of each run.

Visualization is configured in `benchmark_rl_vs_baseline.yaml`:
 ```yaml
 logging:
   visualise: text   # null | text | pictures | video
 ```
 If `visualise` is `null`, RL visual logs are disabled.

---

### Compare results

Comparison files are saved to the RL results directory:

```
~/tbp/results/monty/projects/surf_agent_2obj_eval_mujoco_rl/
├── comparison.csv              # Combined per-episode rows (baseline + RL)
└── comparison_summary.csv      # Summary table
```

Use `--output` to save to a different location:

```bash
python -m tbp.monty.integrations.hybrid_rl.compare_results \
    --baseline ~/tbp/results/monty/projects/baseline_closed \
    --rl ~/tbp/results/monty/projects/surf_agent_2obj_eval_mujoco_rl \
    --output ~/tbp/results/monty/projects/comparisons/closed
```


## Limitations

**Cross-simulator differences.** Differences in normal estimation, collision handling, and contact/snap mechanics can affect navigation behavior across simulators.

**Edge traversal.** The surface snap mechanism can fail at sharp edges (rims). Even a good policy cannot crawl over an edge if the simulator cannot execute the contact transition reliably.

**Air navigation stability.** An agent can lose the surface during wrong surface snap or after a detach action. The current flyby correction is not perfect and can lead to timeout.

**Online learning scope.** Currently only online Q-store learning without normalization is available in the Monty integration. SAC retraining needs additional adoption.

## Future Directions

**Coverage-driven training.** Replace random surface crawling in Monty's model building with goal-directed exploration.

**Model-based navigation.** Once the recognition system has a confident hypothesis, use the learned object model as a world model for planning.

**Real robot deployment.** The architecture is designed for this transition — replace the environment adapter with a real sensor and kinematics interface.
