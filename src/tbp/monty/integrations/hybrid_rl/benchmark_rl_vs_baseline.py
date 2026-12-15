"""Benchmark: JumpToGoal vs RL Navigation vs RL + Directed Exploration.

Runs experiments with identical config (objects, rotations, pretrained model),
only varying the motor policy. Saves results for comparison.

Run:
    python benchmark_rl_vs_baseline.py
"""
import os
import csv
import shutil
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
from collections import defaultdict
from omegaconf import OmegaConf
import hydra
from hydra.core.global_hydra import GlobalHydra


def _load_benchmark_cfg_early():
    """Load YAML config before importing mujoco/qt/monty modules."""
    cfg_path = Path(__file__).parent / "conf" / "benchmark_rl_vs_baseline.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing benchmark config: {cfg_path}")
    return OmegaConf.load(cfg_path)

BENCH_CFG = _load_benchmark_cfg_early()

# Set env vars early (do not override user-provided env)
if BENCH_CFG.get("env") is not None:
    if BENCH_CFG.env.get("monty_data"):
        os.environ.setdefault("MONTY_DATA", os.path.expanduser(BENCH_CFG.env.monty_data))
    if BENCH_CFG.env.get("qt_qpa_platform"):
        os.environ.setdefault("QT_QPA_PLATFORM", str(BENCH_CFG.env.qt_qpa_platform))


from tbp.monty.frameworks.run_env import setup_env
setup_env()

import tbp.monty
from tbp.monty.hydra import instantiate_experiment

from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.frameworks.models.motor_system import MotorSystem

from tbp.monty.integrations.hybrid_rl.mujoco_env_adapter import MuJoCoEnvAdapter
from tbp.monty.integrations.hybrid_rl.rl_goal_policy import RLGoalPolicy
from tbp.monty.integrations.hybrid_rl.rl_policy_selector import RLPolicySelector

from hybrid_rl.envs.surface.sac_trainer import PSACTrainer
from hybrid_rl.envs.surface.experience_extractor import ExperienceExtractor
from tbp.monty.integrations.hybrid_rl.model_downloader import load_best_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ═══ Paths ═══
MONTY_PKG_ROOT = Path(os.path.dirname(tbp.monty.__file__))

MONTY_CONF = str(MONTY_PKG_ROOT / BENCH_CFG.paths.monty_conf_rel)

PRETRAINED = os.path.expanduser(BENCH_CFG.paths.pretrained)

RESULTS_DIR = Path(os.path.expanduser(BENCH_CFG.paths.results_root)) / datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_DIR = Path(os.path.expanduser(BENCH_CFG.paths.log_dir))

# RL models
models_cfg = BENCH_CFG.models
if models_cfg.use_model_downloader:
    # Optional overrides (can be null)
    models_dir = models_cfg.get("models_dir")
    adapt_dir = os.path.expanduser(models_cfg.get("adapt_dir")) if models_cfg.get("adapt_dir") else None
    url = models_cfg.get("url")

    kwargs = {}
    if models_dir:
        kwargs["models_dir"] = Path(os.path.expanduser(models_dir))
    if adapt_dir:
        kwargs["adapt_dir"] = Path(adapt_dir)
    if url:
        kwargs["url"] = url

    Q_STORE, SAC_DIR, ADAPT_Q_DIR, ADAPT_SAC_DIR = load_best_models(**kwargs)
else:
    raise RuntimeError("models.use_model_downloader=false is not implemented yet (provide local paths).")

# ═══ Shared experiment config ═══
EXPERIMENT_OVERRIDES = list(BENCH_CFG.experiment.overrides)
# Inject pretrained path as override (so it is visible in overrides list)
EXPERIMENT_OVERRIDES.insert(1, f"experiment.config.model_name_or_path={PRETRAINED}")

# ═══ RL config (shared between rl_no_de and rl_de5) ═══
RL_CONFIG_BASE = OmegaConf.to_container(BENCH_CFG.rl_config, resolve=True)
MODES = OmegaConf.to_container(BENCH_CFG.modes, resolve=True)


def setup_rl_motor_system(experiment, observe_every_n_steps, visualise):
    """Replace motor system with RLPolicySelector."""

    adapter = MuJoCoEnvAdapter(
        external_sim=experiment.env,
        agent_id="agent_id_0",
        seed=42,
    )

    rl_config = {**RL_CONFIG_BASE, "observe_every_n_steps": observe_every_n_steps}

    rl_config["adapt_q_dir"] = rl_config.get("adapt_q_dir") or ADAPT_Q_DIR
    rl_config["adapt_sac_dir"] = rl_config.get("adapt_sac_dir") or ADAPT_SAC_DIR

    rl_policy = RLGoalPolicy(
        agent_id=AgentID("agent_id_0"),
        sensor_id=SensorID("view_finder"),
        model_path=Q_STORE,
        rl_config=rl_config,
        mujoco_adapter=adapter,
        mesh_path=None,
        max_nav_steps=500,
        log_dir=LOG_DIR,
        visualise=visualise,
    )
    rl_policy.set_experiment_ref(experiment)

    # Force heuristic mode if configured
    if rl_config.get("force_heuristic", False):
        if rl_policy._manager is not None:
            rl_policy._manager.arbitrator._force_heuristic = True
            logger.info("Arbitrator: force_heuristic=True")

    # Load SAC
    if os.path.exists(os.path.join(SAC_DIR, "sac_actor.pt")):
        num_types = len(ExperienceExtractor.get_type_names())
        sac_trainer = PSACTrainer(num_types=num_types,)
        sac_trainer.load(SAC_DIR)
        if rl_policy._manager is not None:
            rl_policy._manager.sac_trainer = sac_trainer

    original_selector = experiment.model.motor_system._policy_selector
    original_policy = original_selector._policy
    original_policy.use_goal_driven_actions = False

    rl_selector = RLPolicySelector(
        rl_goal_policy=rl_policy, default=original_policy,
    )
    experiment.model.motor_system = MotorSystem(policy_selector=rl_selector)

    return adapter


def run_experiment(mode_name):
    mode = MODES[mode_name]
    output_dir = RESULTS_DIR / mode_name
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Running: %s — %s", mode_name, mode["description"])
    logger.info("=" * 60)

    GlobalHydra.instance().clear()

    with hydra.initialize_config_dir(version_base=None, config_dir=MONTY_CONF):
        config = hydra.compose(
            config_name="experiment", overrides=EXPERIMENT_OVERRIDES,
        )

    experiment = instantiate_experiment(config.experiment)
    experiment.__enter__()
    logger.info("Hydra overrides: %s", EXPERIMENT_OVERRIDES)
    try:
        iface = experiment.env_interface
        logger.info("EnvInterface: %s", type(iface))
        logger.info("Object names: %s", getattr(iface, "_object_names", None))
    except Exception:
        pass

    logger.info("MotorSystem selector (initial): %s", type(experiment.model.motor_system._policy_selector))

    lm = experiment.model.learning_modules[0]
    logger.info(f"LM memory: {lm.get_all_known_object_ids()}")

    adapter = None
    try:
        if mode_name != "baseline":
            # ═══ Clean old RL logs ═══
            rl_log_src = Path(Q_STORE).parent / "monty_integration_logs"
            if rl_log_src.exists():
                shutil.rmtree(rl_log_src)
                logger.info("Cleaned old RL logs: %s", rl_log_src)

            visualise = BENCH_CFG.get("logging", {}).get("visualise", None)
            adapter = setup_rl_motor_system(
                experiment, mode["observe_every_n_steps"], visualise
            )
            logger.info("MotorSystem selector (after RL injection): %s", type(experiment.model.motor_system._policy_selector))

        # ═══ Collect metrics after each episode ═══
        episode_results = []
        original_post_episode = experiment.post_episode

        def patched_post_episode(steps):
            # Collect metrics BEFORE post_episode resets things
            model = experiment.model
            env_iface = experiment.env_interface

            result = {
                "mode": mode_name,
                "monty_matching_steps": model.matching_steps,
                "monty_steps": model.episode_steps,
            }

            # Target object
            try:
                target = env_iface.primary_target
                result["primary_target_object"] = target.get("object", "unknown")
                result["primary_target_rotation_euler"] = str(
                    target.get("euler_rotation", "")
                )
            except (AttributeError, TypeError):
                result["primary_target_object"] = "unknown"
                result["primary_target_rotation_euler"] = ""

            # LM results
            for lm in model.learning_modules:
                result["lm_id"] = lm.learning_module_id
                result["terminal_state"] = lm.terminal_state
                result["detected_object"] = lm.detected_object
                result["num_possible_matches"] = len(lm.get_possible_matches())

                # Evidence
                if hasattr(lm, 'current_mlh'):
                    mlh = lm.current_mlh
                    result["highest_evidence"] = mlh.get("evidence", 0)
                    result["most_likely_object"] = mlh.get("graph_id", "")
                else:
                    result["highest_evidence"] = 0
                    result["most_likely_object"] = ""

                # Rotation error
                if hasattr(lm, 'detected_rotation_r') and lm.detected_rotation_r is not None:
                    try:
                        detected_euler = lm.detected_rotation_r.as_euler(
                            'xyz', degrees=True
                        )
                        result["detected_rotation"] = str(
                            np.round(detected_euler, 3).tolist()
                        )
                    except Exception:
                        result["detected_rotation"] = ""
                else:
                    result["detected_rotation"] = ""

                result["detected_pose"] = str(
                    np.round(lm.detected_pose, 4).tolist()
                    if lm.detected_pose[0] is not None else ""
                )
                result["symmetry_evidence"] = getattr(lm, 'symmetry_evidence', 0)

                # Performance
                if lm.terminal_state == "match":
                    if (lm.detected_object is not None 
                        and result["primary_target_object"] in str(lm.detected_object)):
                        result["primary_performance"] = "correct"
                    else:
                        result["primary_performance"] = "incorrect"
                elif lm.terminal_state == "no_match":
                    result["primary_performance"] = "no_match"
                elif lm.terminal_state == "time_out":
                    result["primary_performance"] = "time_out"
                else:
                    result["primary_performance"] = str(lm.terminal_state)

                # GSG goals
                result["goal_states_attempted"] = len(
                    lm.buffer.stats.get("goal_states", [])
                )
                result["goal_state_achieved"] = lm.buffer.stats.get(
                    "goal_state_achieved", 0
                )

                break  # only first LM

            episode_results.append(result)
            logger.info(
                "EPISODE RESULT [%s]: obj=%s perf=%s "
                "matching=%d monty=%d evidence=%.2f goals=%d",
                mode_name,
                result.get("primary_target_object"),
                result.get("primary_performance"),
                result.get("monty_matching_steps", 0),
                result.get("monty_steps", 0),
                result.get("highest_evidence", 0),
                result.get("goal_states_attempted", 0),
            )

            # finish episode in controller
            if mode_name != "baseline":
                _selector = experiment.model.motor_system._policy_selector
                _policy = _selector._rl_goal
                _policy._finish_navigation(result["primary_performance"])

            # Call original
            original_post_episode(steps)

        experiment.post_episode = patched_post_episode

        # ═══ Run ═══
        import time
        t0 = time.time()
        experiment.run()
        elapsed = time.time() - t0
        logger.info("Experiment %s completed in %.1f seconds", mode_name, elapsed)

        # ═══ Save results to CSV ═══
        if episode_results:
            dest = output_dir / "eval_stats.csv"
            fieldnames = episode_results[0].keys()
            with dest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(episode_results)
            logger.info("Saved %d episodes → %s", len(episode_results), dest)

        # ═══ Copy RL logs ═══
        if mode_name != "baseline":
            rl_log_src = Path(Q_STORE).parent / "monty_integration_logs"
            if rl_log_src.exists():
                shutil.copytree(rl_log_src, output_dir / "rl_logs", dirs_exist_ok=True)

    except Exception as e:
        logger.error("Failed %s: %s", mode_name, e, exc_info=True)
    finally:
        if adapter:
            adapter.close()
        experiment.__exit__(None, None, None)

def compare_results():
    """Load all results and build comparison table."""
    all_rows = []
    for mode_name in MODES:
        csv_path = RESULTS_DIR / mode_name / "eval_stats.csv"
        if not csv_path.exists():
            logger.warning("Missing results for %s", mode_name)
            continue
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                all_rows.append(row)

    if not all_rows:
        logger.error("No results to compare!")
        return

    # Save combined
    combined_path = RESULTS_DIR / "comparison.csv"
    with combined_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    # Print summary
    summary = defaultdict(lambda: {
        "correct": 0, "total": 0,
        "matching_steps": [], "monty_steps": [],
        "goals_attempted": [], "evidence": [],
    })

    for row in all_rows:
        mode = row["mode"]
        s = summary[mode]
        s["total"] += 1
        if row.get("primary_performance") == "correct":
            s["correct"] += 1
        s["matching_steps"].append(int(row.get("monty_matching_steps", 0)))
        s["monty_steps"].append(int(row.get("monty_steps", 0)))
        s["goals_attempted"].append(int(row.get("goal_states_attempted", 0)))
        s["evidence"].append(float(row.get("highest_evidence", 0)))

    logger.info("\n" + "=" * 80)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 80)
    header = f"{'Mode':<15} {'Acc':>5} {'MatchSteps':>11} {'MontySteps':>11} {'Goals':>6} {'Evidence':>9}"
    logger.info(header)
    logger.info("-" * 80)

    for mode in MODES:
        if mode not in summary:
            continue
        s = summary[mode]
        acc = f"{s['correct']}/{s['total']}"
        ms = f"{np.mean(s['matching_steps']):.1f}±{np.std(s['matching_steps']):.1f}"
        es = f"{np.mean(s['monty_steps']):.1f}±{np.std(s['monty_steps']):.1f}"
        ga = f"{np.mean(s['goals_attempted']):.1f}"
        ev = f"{np.mean(s['evidence']):.1f}"
        logger.info(f"{mode:<15} {acc:>5} {ms:>11} {es:>11} {ga:>6} {ev:>9}")

    logger.info("=" * 80)
    logger.info("Results saved to: %s", RESULTS_DIR)


if __name__ == "__main__":

    GlobalHydra.instance().clear()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for mode_name in MODES:
        run_experiment(mode_name)

    compare_results()