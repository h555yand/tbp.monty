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

### Integration Components

| Component | Role |
|-----------|------|
| **RLPolicySelector** | Routes GSG goals to RL navigation, SM goals to LookAt, no goals to default crawl. Drop-in replacement for DistantPolicySelector |
| **RLGoalPolicy** | Navigates agent along object surface to GSG target using Q+SAC hybrid controller |
| **MuJoCoEnvAdapter** | Bridges RL controller with shared MuJoCo simulator via ray-cast surface snapping |


## What changes vs baseline

**Baseline Monty** uses `JumpToGoal`.  
This is teleportation. The sensor jumps to each goal pose.

**RL integration** replaces teleportation with navigation.  
The agent moves on the object surface to the same goal pose.

Optionally, we enable **directed exploration**.  
During navigation we send intermediate observations to the Learning Module.

## Where RL is wired in

The RL policy is enabled in the benchmark script, not in the standard Monty YAML.  
The key line is a motor system replacement:

```python
experiment.model.motor_system = MotorSystem(policy_selector=rl_selector)
```

This happens in:

- `src/tbp/monty/integrations/hybrid_rl/benchmark_rl_vs_baseline.py`
  - function: `setup_rl_motor_system(...)`

Main components:

- `rl_goal_policy.py` (`RLGoalPolicy`)  
  Runs one navigation episode to a single Monty goal.
- `rl_policy_selector.py` (`RLPolicySelector`)  
  Routes goal actions to RL, and keeps the default policy as fallback.
- `mujoco_env_adapter.py` (`MuJoCoEnvAdapter`)  
  Exposes the geometric signals needed by `hybrid_rl`.

Model auto-download:

- `model_downloader.py`  
  Downloads base models. It also supports “adapt” checkpoints.

## Configuration

The benchmark is controlled by this YAML:

- `src/tbp/monty/integrations/hybrid_rl/conf/benchmark_rl_vs_baseline.yaml`

It contains:

- env vars (`MONTY_DATA`, `QT_QPA_PLATFORM`)
- Monty Hydra overrides (objects, eval steps, epochs, pretrained model path)
- modes (`baseline`, `rl_de5`)
- model download settings (release URL, adapt dir)

## Setup (conda env)

Create the environment (example):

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

## How to run the YCB MuJoCo benchmark

YCB MuJoCo assets are expected at:

```
~/tbp/data/mujoco/objects/ycb
```

## Choose object pairs for training (MuJoCo YCB)

Training uses two configs:

1) **env interface** config defines the object pair and rotations  
2) **experiment** config runs the training and sets the run name and output paths

### Step 1. Set the training object pair (env interface)

Edit:

`src/tbp/monty/conf/env_interface/tutorial_train_2obj_predefined.yaml`

Example (train on `mug` vs `bowl`):

```yaml
# @package experiment.config

do_train: true
train_env_interface_args:
  object_names:
    - mug
    - bowl

  object_init_sampler:
    _target_: tbp.monty.frameworks.environments.object_init_samplers.Predefined
    rotations: ${constants.rotations_all}

train_env_interface_class: ${monty.class:tbp.monty.experiment.environment.OneObjectPerEpisodeInterface}
```

Notes:
- `object_names` is the training pair.
- For closed objects you can use:
  - `master_chef_can`, `cracker_box`
- `rotations: ${constants.rotations_all}` uses the predefined “good view” rotations.

### Step 2. Set a unique run name (experiment config)

Edit:

`src/tbp/monty/conf/experiment/tutorial/surf_agent_2obj_train_mujoco.yaml`

Set:

```yaml
experiment:
  config:
    logging:
      output_dir: ${path.expanduser:"~/tbp/results/monty/projects"}
      run_name: surf_agent_1lm_2obj_train_mujoco_rl
```

Important:
- Use a **different `run_name` per object pair**.  
  Example:
  - `surf_agent_1lm_2obj_train_mujoco_closed_can_vs_box`
  - `surf_agent_1lm_2obj_train_mujoco_hollow_mug_vs_bowl`

This avoids manual renaming later.

### Step 3. Train Monty

Run:

```bash
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco
```

The output will be in:

```
~/tbp/results/monty/projects/<run_name>/
```

The pretrained model will be in:

```
~/tbp/results/monty/projects/<run_name>/pretrained
```

---

## Using the trained model in the RL benchmark

The RL benchmark needs the pretrained Monty model path.

In:

`src/tbp/monty/integrations/hybrid_rl/conf/benchmark_rl_vs_baseline.yaml`

Set:

```yaml
paths:
  pretrained: "~/tbp/results/monty/projects/<run_name>/pretrained"
```

Example:

```yaml
paths:
  pretrained: "~/tbp/results/monty/projects/surf_agent_1lm_2obj_train_mujoco_hollow_mug_vs_bowl/pretrained"
```

Notes:
- You do **not** need to manually rename `pretrained` folders.
- Train each object pair with a unique `run_name`.
- Then point the benchmark to the matching `<run_name>/pretrained`.

---

## Typical workflow (two benchmarks)

If you want two comparisons:

1) Closed pair:
- train with `object_names=[master_chef_can, cracker_box]`
- run benchmark on the same pair

2) Hollow pair:
- train with `object_names=[mug, bowl]`
- run benchmark on the same pair

Use different `run_name` values for the two training runs.


## Run the benchmark

Run:

```bash
python src/tbp/monty/integrations/hybrid_rl/benchmark_rl_vs_baseline.py
```

The script reads:

- `src/tbp/monty/integrations/hybrid_rl/conf/benchmark_rl_vs_baseline.yaml`

It then runs all modes listed in that YAML and writes the results into the output folder.

---

### Modes (baseline vs RL)

Modes are defined in the YAML:

```yaml
modes:
  baseline:
    description: "Standard Monty with JumpToGoal (teleportation)"

  rl_de5:
    description: "RL navigation + directed exploration"
    observe_every_n_steps: 5
```
Note: 
- `baseline` uses the standard Monty motor policy (JumpToGoal).
- `rl_de5` injects the RL motor system and enables directed exploration.
- currently `observe_every_n_steps > 0` enables directed exploration, but the trigger is adaptive (see `_should_observe()`).

---

### How to set “directed exploration”
With navigation, reaching a goal takes multiple steps. We use these steps for directed exploration by sending intermediate observations to Monty’s Learning Module.

We trigger observations with simple rules:
- large change in surface normal (new face / edge)
- large change in curvature
- distance-adaptive interval: sparse far from the goal and dense near the goal
- quality filters: skip off-object or low-quality readings

The Learning Module processes these observations in the same way as goal observations. This allows early recognition: if intermediate evidence is sufficient, the episode can terminate before reaching the target.

#### Current trigger policy is adaptive (`rl_goal_policy.py -> _should_observe()`), not a fixed “every N” interval
- `observe_every_n_steps: 0` disables directed exploration
- `observe_every_n_steps: >0` enables directed exploration
---

### Useful benchmark settings to change

#### 1) Objects (the evaluated pair)
Edit the Hydra override in the YAML:

```yaml
experiment:
  overrides:
    - "experiment.config.eval_env_interface_args.object_names=[master_chef_can, cracker_box]"
```

Example for hollow objects:

```yaml
experiment:
  overrides:
    - "experiment.config.eval_env_interface_args.object_names=[mug, bowl]"
```

#### 2) Evaluation length
These two overrides control evaluation size:

```yaml
experiment:
  overrides:
    - "experiment.config.n_eval_epochs=5"
    - "experiment.config.max_eval_steps=50"
```

- `n_eval_epochs` is number of epochs (per predefined rotation set).
- `max_eval_steps` is the step budget for monty_matching_steps in Monty.


#### 3) Which pretrained Monty model is used
Set:

```yaml
paths:
  pretrained: "~/tbp/results/monty/projects/<run_name>/pretrained"
```

This must match the object pair you trained on.

#### 4) Force heuristic navigation (debug / stability)
In the YAML:

```yaml
rl_config:
  force_heuristic: true
```

What it does:

- The Hybrid RL controller still runs inside Monty.
- But the arbitrator always selects the **heuristic** action source.
- Learned parts (Q-store, SAC) are not used for action choice.

Why it is useful:

1) **No dependency on trained models**  
   Results do not depend on Q-store or SAC quality.  
   This is useful if model files change, or if you want a simple baseline.

2) **Stable “medium” performance on new objects**  
   Adaptive hybrid behavior is not fully active.  
   But navigation is usually stable at a consistent level.  
   This helps when you benchmark on objects that were not used for training, and you do not want to adapt or retrain.

3) **Good enough to test “teleport → navigation”**  
   If your main goal is to test system-level effects (more steps, fewer goals, different evidence flow), heuristic-only navigation can be sufficient.

Notes:
- You still get RL navigation logs, because the same pipeline is used.
- If you want learned behavior, set `force_heuristic: false`.

---


## Outputs and results

### Results folder (benchmark summary)

Benchmark results are saved to:

```
~/tbp/results/monty/projects/rl_benchmark/<YYYYMMDD_HHMMSS>/
```

Files:

- `comparison.csv`  
  Combined per-episode results for all modes.
- `<mode>/eval_stats.csv`  
  Per-episode stats for a single mode (baseline or RL).

### CSV columns (benchmark metrics)

Key columns:

- `mode`  
  `baseline` or `rl_de5` (or your custom modes).
- `primary_target_object`  
  Target object name for the episode.
- `primary_performance`  
  Monty end result: `correct`, `incorrect`, `no_match`, `time_out`.
- `monty_matching_steps`  
  Steps used by Monty matching logic.
- `monty_steps`  
  Total steps in the Monty episode.
- `goal_states_attempted`  
  Number of hypothesis-testing goals requested by GSG.
- `highest_evidence`  
  Evidence score for the most likely hypothesis.

---

### RL navigation logs (detailed)

During RL runs the integration writes logs to a global folder:

```
~/tbp/results/monty/projects/monty_integration_logs/
```
This folder is created by `RLGoalPolicy`.  
It is **cleared at start** of each run.

What it contains (typical):

- `episode_log.json`  
  One entry per navigation episode (object name, success flag, termination type,
  steps, start/final distance).
- `adaptive_log_<N>.json` (optional, every `save_every_n_episodes`)  
  Arbitrator and adaptation stats snapshot.
- `actions.txt` / per-episode action traces (if produced by the visualizer)  
  Step-by-step action details. It includes action type, parameters, debug info,
  chosen source (Q/SAC/blend/heuristic), and distance to goal.

Visualization is configured in `benchmark_rl_vs_baseline.yaml`:
 ```yaml
 logging:
   visualise: text   # null | text | pictures | video
 ```
 If `visualise` is `null`, RL visual logs are disabled.

---

### Episode termination and RL status

If Monty ends the episode early (match/no_match/time_out), RL navigation is stopped.
We count this RL navigation as success if it took <200 navigation steps (heuristic threshold).

---

## Results examples

We compare Monty recognition with teleportation against Monty with adaptive navigation and directed exploration.  
We run 10 episodes per configuration on two YCB object pairs: a closed pair (master_chef_can vs cracker_box) and a hollow pair (mug vs bowl).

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

## Scope

This case study is not a full benchmark. This is a benchmark-style integration. Its goal is to show that an adaptive surface navigation controller can be used as a plug-in motor module inside an existing recognition system, and that movement itself can be informative. It injects RL at runtime in the benchmark script.

A cleaner integration would make RL selectable via standard Monty experiment YAML.  
This is future work and a good community contribution.

## Case Study Limitations (Monty/MuJoCo)

These limitations are specific to the Monty/MuJoCo integration and the current simulator mechanics.

**Edge traversal.**  
The surface snap mechanism can fail at sharp edges (for example, rims). Even a good policy cannot crawl over an edge if the simulator cannot execute the contact transition reliably.

**Air navigation stability.**  
An agent can lose the surface during wrong surface snap or after a detach action when it gets stuck. The current flyby correction is not perfect and can lead to timeout.

**Cross-simulator differences.**  
Differences in normal estimation, collision handling, and contact/snap mechanics can affect navigation behavior across simulators. We mitigate this with geometric state features and by using MuJoCo mesh information, but transfer remains a practical challenge.

**Complete training options**
Now only online Q-store learining is available in Monty inegration. SAC retraining needs additional adoption.

## Case Study Future Directions

**Coverage-driven training.**  
Replace random surface crawling in Monty’s model building with goal-directed exploration. A coverage goal generator can analyze the growing object model and direct the agent to unexplored areas.

**Model-based navigation.**  
Once the recognition system has a confident hypothesis about object identity, use the learned object model as a world model for planning actions and choosing goals.

**Real robot deployment.**  
The architecture is designed for this transition. A robot deployment would reuse the same controller and arbitration logic, but replace the environment adapter with a real sensor and kinematics interface.
