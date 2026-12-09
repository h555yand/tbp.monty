### This is the fork from original tbp.monty that uses [hybrid RL library](https://github.com/h555yand/hybrid_rl/tree/monty) as an external module to focus on benefits of replacing teleportation with realistic navigation using reinforcement learning. 

# 1. Introduction and current results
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

## Directed Exploration While Moving

Teleportation makes movement free, but it also discards information along the path. With navigation, reaching a goal takes multiple steps. We use these steps for directed exploration by sending intermediate observations to Monty’s Learning Module.

We trigger observations with simple rules:
- large change in surface normal (new face / edge)
- large change in curvature
- distance-adaptive interval: sparse far from the goal and dense near the goal
- quality filters: skip off-object or low-quality readings

The Learning Module processes these observations in the same way as goal observations. This allows early recognition: if intermediate evidence is sufficient, the episode can terminate before reaching the target.

## Results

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

This case study is not a full benchmark. Its goal is to show that an adaptive surface navigation controller can be used as a plug-in motor module inside an existing recognition system, and that movement itself can be informative.

## Case Study Limitations (Monty/MuJoCo)

These limitations are specific to the Monty/MuJoCo integration and the current simulator mechanics. They do not change the core adaptive control loop, but they affect end-to-end deployment quality.

**Edge traversal.**  
The surface snap mechanism can fail at sharp edges (for example, rims). Even a good policy cannot crawl over an edge if the simulator cannot execute the contact transition reliably.

**Air navigation stability.**  
An agent can lose the surface during wrong surface snap or after a detach action when it gets stuck. The current flyby correction is not perfect and can lead to timeout.

**Cross-simulator differences.**  
Differences in normal estimation, collision handling, and contact/snap mechanics can affect navigation behavior across simulators. We mitigate this with geometric state features and by using MuJoCo mesh information, but transfer remains a practical challenge.

## Case Study Future Directions

**Coverage-driven training.**  
Replace random surface crawling in Monty’s model building with goal-directed exploration. A coverage goal generator can analyze the growing object model and direct the agent to unexplored areas.

**Model-based navigation.**  
Once the recognition system has a confident hypothesis about object identity, use the learned object model as a world model for planning actions and choosing goals.

**Real robot deployment.**  
The architecture is designed for this transition. A robot deployment would reuse the same controller and arbitration logic, but replace the environment adapter with a real sensor and kinematics interface.

---
# 2. How to setup and run experiment

## 2.1 Create environment
### Changes in environment.yml:
- set python=3.9 for mujoco==3.3.3
- comment aihabitat as a heavy module that I don't use
- add hybrid_rl module
- add dependensies for hybrid_rl

```
conda env create -f environment.yml --solver=libmamba
conda activate tbp.monty.hybrid_rl
pip install numpy==1.23.5 

```

### To update only hybrid_rl
conda activate tbp.monty.hybrid_rl
pip install --upgrade --force-reinstall --no-deps "hybrid_rl @ git+https://github.com/h555yand/hybrid_rl.git@monty"


## 2.2 Choose your favorite YCB MuJoCo objects
I describe my experience for 2 mujoco objects: cracker_box, master_chef_can. You can use it as an example.
YCB MuJoCo objects are placed here ~/tbp/data/mujoco/objects/ycb
I used these files: 
```
src/tbp/monty/conf/env_interface/tutorial_train_2obj_predefined.yaml
src/tbp/monty/conf/experiment/tutorial/surf_agent_2obj_train_mujoco.yaml
src/tbp/monty/conf/experiment/tutorial/surf_agent_2obj_eval_mujoco.yaml
```

## 2.3 Train Monty model
```
python run.py experiment=tutorial/surf_agent_2obj_train_mujoco
```

## 2.4 Run benchmark_rl vs teleportation baseline experiment

hybrid_rl setup:
- Q-store, SAC models are downloaded at the first run. Current Q-store, SAC models are not final and in active development
- for stable baseline level navigation hueristics are used by default ("force_heuristic": True,) 

There are two modes to compare:
MODES = {
    "baseline": {"description": "Standard Monty with JumpToGoal"},
    "rl_de5":   {"description": "RL Navigation + directed exploration"},
}

```
python src/tbp/monty/integrations/hybrid_rl/benchmark_rl_vs_baseline.py
```

## 2.5 Results will be 
- ~tbp/results/monty/projects/rl_benchmark/20261014_170525/comparison.csv
20261014_170525 - dynamic folder with date and time of experiment  
Сomparison of baseline vs rl_de5 similar to described above
- ~tbp/results/monty/projects/monty_integration_logs  
Detailed logs with pictures of RL navigations


