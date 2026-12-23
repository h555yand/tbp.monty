"""RLGoalPolicy: drop-in replacement for JumpToGoal using RL navigation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import quaternion as qt
from scipy.spatial.transform import Rotation as Rot
import os
import shutil

from tbp.monty.cmp import Goal, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.motor_system import ExperimentMotorSystem
from tbp.monty.frameworks.actions.actions import SetAgentPose, SetSensorRotation
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.abstract_monty_classes import Observations
from tbp.monty.frameworks.models.motor_policies import (
    MotorPolicy,
    MotorPolicyResult,
    PolicyStatus,
)
from tbp.monty.frameworks.models.motor_system_state import MotorSystemState
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.memento import Memento

from hybrid_rl.envs.surface.arbitrator import sac_to_discrete
from hybrid_rl.envs.surface.experience_extractor import ExperienceExtractor
from tbp.monty.integrations.hybrid_rl.monty_rl_bridge import MontyRLBridge
from hybrid_rl.envs.surface.rl_goal_approach_controller import RLGoalApproachController
from hybrid_rl.envs.surface.lightweight_env import LightweightEnv
from hybrid_rl.envs.surface.adaptive_manager import AdaptiveTrainingManager
from hybrid_rl.envs.surface.visualize_env import EpisodeVisualizer
from hybrid_rl.envs.surface.sac_trainer import PSACTrainer

if TYPE_CHECKING:
    from hybrid_rl.envs.surface.adaptive_manager import AdaptiveTrainingManager
    from tbp.monty.integrations.hybrid_rl.mujoco_env_adapter import MuJoCoEnvAdapter

logger = logging.getLogger(__name__)


class RLGoalPolicy(MotorPolicy):

    def __init__(
        self,
        agent_id: AgentID,
        sensor_id: SensorID,
        model_path: str,
        rl_config: Dict[str, Any],
        mujoco_adapter: Optional["MuJoCoEnvAdapter"] = None,
        mesh_path: Optional[str] = None,
        max_nav_steps: int = 200,
        enable_online_learning: bool = True,
        log_dir: Path = None,
        visualise: str | None = None
    ):
        self._agent_id = agent_id
        self._sensor_id = sensor_id
        self._max_nav_steps = max_nav_steps
        self._enable_learning = enable_online_learning

        self._nav_active: bool = False
        self._nav_steps: int = 0
        self._current_goal: Optional[Goal] = None
        self._last_termination: Optional[str] = None
        self._prev_goals_reached: int = 0
        self._monty_goal_pose_mm: Optional[np.ndarray] = None
        self._rl_goal_pose_mm: Optional[np.ndarray] = None
        self._last_observe_pos: Optional[np.ndarray] = None
        self._last_observe_step: int = 0
        self._last_observe_normal: Optional[np.ndarray] = None
        self._last_observe_k1: Optional[float] = None
        self._stuck_counter: int = 0
        self._last_loaded_object = ""
        self._last_valid_pos: Optional[np.ndarray] = None
        self._last_valid_euler: Optional[np.ndarray] = None

        # ═══ Resolve model path (download if needed) ═══
        if not model_path:
            from tbp.monty.integrations.hybrid_rl.model_downloader import (
                ensure_models,
            )
            model_path, _ = ensure_models()
            logger.info("Auto-resolved model_path: %s", model_path)

        self._controller_path = model_path

        # ═══ Logging ═══
        if log_dir is not None:
            self._log_dir = Path(log_dir) / "monty_integration_logs"
        else:
            self._log_dir = Path(os.path.expanduser(
                "~/tbp/results/monty/projects"
            )) / "monty_integration_logs"
        if self._log_dir.exists() and self._log_dir.is_dir():
            shutil.rmtree(self._log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._episode_log: list[dict] = []

        self._save_every_n_episodes: int = rl_config.get(
            "save_every_n_episodes", 50
        )

        # ═══ Resolve adapt paths ═══
        self._adapt_q_dir = rl_config.get("adapt_q_dir", "")
        self._adapt_sac_dir = rl_config.get("adapt_sac_dir", "")
        if not self._adapt_q_dir or not self._adapt_sac_dir:
            from tbp.monty.integrations.hybrid_rl.model_downloader import (
                get_adapt_dirs,
            )
            aq, as_ = get_adapt_dirs()
            if not self._adapt_q_dir:
                self._adapt_q_dir = aq
            if not self._adapt_sac_dir:
                self._adapt_sac_dir = as_

        self._total_nav_episodes: int = 0
        self._current_poses: list = []
        self._action_explanations: list[str] = []
        self._action_short_labels: list[str] = []
        self._start_distance: float = 0.0
        self._monty_start_pos_mm: Optional[np.ndarray] = None
        self._current_object_name: str = "unknown"
        self._experiment_ref = None

        self._observe_every_n_steps: int = rl_config.get(
            "observe_every_n_steps", 0
        )

        # ═══ Load controller (adapt > base) ═══
        adapt_config = {**rl_config, "mode": "adaptive"}
        if self._adapt_q_dir and os.path.exists(
            os.path.join(self._adapt_q_dir, "config.json")
        ):
            logger.info("Loading adapt Q-store from %s", self._adapt_q_dir)
            self._controller = RLGoalApproachController.load(
                self._adapt_q_dir,
                agent_id=str(agent_id),
                config=adapt_config,
            )
        else:
            logger.info("Loading base Q-store from %s", model_path)
            self._controller = RLGoalApproachController.load(
                model_path,
                agent_id=str(agent_id),
                config=adapt_config,
            )
        self._controller.mode = "adaptive"

        # config from loaded model
        rl_config = self._controller.config
        self._rl_config = rl_config

        # ═══ Bridge: deferred if no adapter ═══
        if mujoco_adapter is not None:
            self._bridge = MontyRLBridge(agent_id, rl_config, mujoco_adapter)
        else:
            self._bridge = None

        # ═══ Manager ═══
        self._manager: Optional[AdaptiveTrainingManager] = None
        if mesh_path:
            trimesh_env = LightweightEnv(mesh_path)
        else:
            trimesh_env = None

        self._manager = AdaptiveTrainingManager(
            controller=self._controller,
            env=trimesh_env,
            config=rl_config,
            runs_dir=str(Path(model_path).parent),
            mesh_path=mesh_path,
            sac_proven_threshold=0.7,
        )

        # Load SAC: adapt > base
        from tbp.monty.integrations.hybrid_rl.model_downloader import (
            ensure_models,
        )
        _, base_sac_dir = ensure_models()

        adapt_sac_actor = os.path.join(
            self._adapt_sac_dir, "sac_actor.pt"
        )
        base_sac_actor = os.path.join(base_sac_dir, "sac_actor.pt")

        num_types = len(ExperienceExtractor.get_type_names())

        if os.path.exists(adapt_sac_actor):
            sac_trainer = PSACTrainer(num_types=num_types)
            sac_trainer.load(self._adapt_sac_dir)
            self._manager.sac_trainer = sac_trainer
            logger.info("Loaded adapt SAC from %s", self._adapt_sac_dir)
        elif os.path.exists(base_sac_actor):
            sac_trainer = PSACTrainer(num_types=num_types)
            sac_trainer.load(base_sac_dir)
            self._manager.sac_trainer = sac_trainer
            logger.info("Loaded base SAC from %s", base_sac_dir)
        else:
            logger.info("No SAC model found; running without SAC.")

        if not mesh_path:
            logger.info(
                "AdaptiveManager: inference-only mode "
                "(no mesh -> no offline retrain, SAC inference OK)"
            )

        # ═══ Visualizer ═══
        self._visualizer = None
        visualise = rl_config.get("visualise", None) or visualise
        if visualise:
            try:
                self._visualizer = EpisodeVisualizer(
                    output_dir=self._log_dir,
                    mesh_name="monty_nav",
                    stage="monty_integration",
                    max_per_type_per_level=10,
                    num_levels=3,
                    visualize_mode=str(visualise),
                )
            except Exception:
                pass

        logger.info(
            "RLGoalPolicy initialized: agent=%s, model=%s, "
            "max_steps=%d, online_learning=%s, bridge=%s",
            agent_id, model_path, max_nav_steps,
            enable_online_learning, self._bridge is not None,
        )

    def __call__(self, ctx, observations, state, percept, goal):
        if self._bridge is None:
            raise RuntimeError(
                "RLGoalPolicy: adapter not wired. "
                "Call set_adapter() before using the policy."
            )
        if self._nav_active and not self._controller.is_active:
            return self._finish_navigation()

        if goal is not None and not self._nav_active:
            if goal.location is None:
                return MotorPolicyResult([])
            return self._start_navigation(state, percept, goal)

        if self._nav_active:
            return self._navigation_step(state, percept)

        return MotorPolicyResult([])

    def fixme_provide_motor_system(self, motor_system):
        pass

    def reset(self):
        self._nav_active = False
        self._nav_steps = 0
        self._current_goal = None
        self._last_termination = None
        self._prev_goals_reached = self._controller._total_goals_reached
        self._monty_goal_pose_mm = None
        self._rl_goal_pose_mm = None
        self._monty_start_euler = None
        self._last_observe_pos = None
        self._last_observe_step = 0
        self._last_observe_normal = None
        self._last_observe_k1 = None
        self._stuck_counter = 0
        self._last_valid_pos = None
        self._last_valid_euler = None
        # ═══ Ensure GSG is re-enabled on reset ═══
        self._set_gsg_navigation_active(False)

    def state_dict(self):
        return {"nav_active": self._nav_active, "nav_steps": self._nav_steps}

    def load_state_dict(self, memento):
        self._nav_active = memento.get("nav_active", False)
        self._nav_steps = memento.get("nav_steps", 0)

    @property
    def is_navigating(self):
        return self._nav_active

    def get_stats(self):
        stats = {
            "nav_active": self._nav_active,
            "nav_steps": self._nav_steps,
            "last_termination": self._last_termination,
            "controller": self._controller.get_stats(),
        }
        if self._manager:
            stats["adaptive"] = self._manager.get_stats()
            stats["arbitrator"] = self._manager.arbitrator.get_stats()
        return stats

    def set_object_name(self, name: str):
        """Set current object name for logging."""
        self._current_object_name = name

    def set_experiment_ref(self, experiment):
        """Store reference to Monty experiment for object name lookup."""
        self._experiment_ref = experiment

    def _get_object_name_from_experiment(self) -> str:
        """Get current object name from Monty experiment."""
        exp = self._experiment_ref
        if exp is None:
            return ""

        try:
            return str(exp.logger_args["target"]["object"])
        except (AttributeError, KeyError, TypeError):
            return ""
                
    def _start_navigation(self, state, percept, goal):
        self._current_goal = goal
        self._nav_active = True
        self._nav_steps = 0
        self._last_termination = None
        self._prev_goals_reached = self._controller._total_goals_reached

        # ═══ 1) Save original Monty goal and start position ═══
        goal_pose_mm = self._bridge.goal_to_pose_mm(goal)
        self._monty_goal_pose_mm = goal_pose_mm.copy()
        self._monty_start_pos_mm = np.array(
            state[self._agent_id].position, dtype=float
        ) * 1000.0
        self._monty_start_euler = self._bridge._adapter._get_euler_deg().copy()

        # ═══ 2) Update object geometry (mesh + center + extents) ═══
        if not self._bridge._adapter._owns_sim:
            # Auto-detect object name
            obj_name = ""
            if self._experiment_ref is not None:
                try:
                    obj_name = self._get_object_name_from_experiment()
                except Exception:
                    pass

            if obj_name:
                self._current_object_name = obj_name

                # Load/update MJ mesh if object changed
                if obj_name != self._last_loaded_object:
                    self._last_loaded_object = obj_name
                    self._bridge._adapter.update_object(
                        mujoco_object_name=obj_name,
                        mesh_name=obj_name,
                    )
                    logger.info("Updated mesh for %s", obj_name)

            # Fallback: discover via ray cast (only if no mesh loaded)
            if not self._bridge._adapter._has_cad:
                agent_pos_mm = self._bridge._adapter._get_pos_mj_mm()
                goal_hint = (goal_pose_mm[:3] + agent_pos_mm) / 2.0
                self._bridge._adapter.discover_object(
                    hint_pos_mm=goal_hint
                )

            logger.info(
                "  object props: center=%s extents=%s has_cad=%s",
                self._bridge._adapter._mj_center_mm.round(1).tolist(),
                self._bridge._adapter._mj_extents_mm.round(1).tolist(),
                self._bridge._adapter._has_cad,
            )

        # ═══ 3) Set goal (needs mesh for goal normal) ═══
        self._bridge.set_goal(goal)

        # ═══ 4) Suppress GSG goal generation during RL navigation ═══
        self._set_gsg_navigation_active(True)

        # ═══ 5) Snap agent to surface ═══
        original_snap = self._bridge._adapter._snap_max_dist
        self._bridge._adapter._snap_max_dist = 35.0
        snap_ok = self._bridge._adapter._snap_to_surface()
        self._bridge._adapter._snap_max_dist = original_snap

        start_pos_mm = self._bridge._adapter._get_pos_mj_mm()
        start_sensor = self._bridge._adapter.get_sensor_data()

        logger.info(
            "  agent snap: ok=%s depth=%.1f on_object=%s",
            snap_ok,
            start_sensor.get("depth", -1),
            start_sensor.get("on_object", False),
        )

        # Validate snap — agent must be on surface
        if not start_sensor.get("on_object", False):
            logger.info(
                "  snap validation FAILED: depth=%.1f, on_object=%s. "
                "Re-snapping toward object center.",
                start_sensor.get("depth", -1),
                start_sensor.get("on_object", False),
            )

            center = self._bridge._adapter._mj_center_mm
            pos = self._bridge._adapter._get_pos_mj_mm()
            to_center = center - pos
            to_center_len = float(np.linalg.norm(to_center))

            if to_center_len > 1e-8:
                to_center_dir = to_center / to_center_len
                euler = self._bridge._adapter._look_at_direction(
                    to_center_dir
                )
                self._bridge._adapter._set_pose_mj_mm(pos, euler)

                self._bridge._adapter._snap_max_dist = 50.0
                snap_ok = self._bridge._adapter._snap_to_surface()
                self._bridge._adapter._snap_max_dist = original_snap

                start_pos_mm = self._bridge._adapter._get_pos_mj_mm()
                start_sensor = self._bridge._adapter.get_sensor_data()

                logger.info(
                    "  re-snap result: ok=%s depth=%.1f on_object=%s",
                    snap_ok,
                    start_sensor.get("depth", -1),
                    start_sensor.get("on_object", False),
                )

        # ═══ Additional validation: depth must be reasonable ═══
        if start_sensor.get("depth", 100) > 10.0 and self._bridge._adapter._has_cad:
            # Snap found wrong surface. Try snapping via mesh nearest.
            snapper = self._bridge._adapter._ensure_snapper()
            if snapper is not None:
                agent_pos = self._bridge._adapter._get_pos_mj_mm()
                closest, dist_s, face_s = snapper.mesh.nearest.on_surface([agent_pos])
                normal_s = snapper.mesh.face_normals[face_s[0]].copy()
                normal_s /= np.linalg.norm(normal_s) + 1e-12
                to_agent = agent_pos - closest[0]
                if np.dot(normal_s, to_agent) < 0:
                    normal_s = -normal_s
                
                snap_pos = closest[0] + normal_s * 2.0
                snap_euler = self._bridge._adapter._look_at_direction(-normal_s)
                self._bridge._adapter._set_pose_mj_mm(
                    snap_pos, self._bridge._adapter._normalize_euler(snap_euler)
                )
                
                start_pos_mm = self._bridge._adapter._get_pos_mj_mm()
                start_sensor = self._bridge._adapter.get_sensor_data()
                
                logger.info(
                    "  mesh re-snap: depth=%.1f on_object=%s",
                    start_sensor.get("depth", -1),
                    start_sensor.get("on_object", False),
                )
                
        # ═══ Track last valid on-surface position ═══
        if start_sensor.get("on_object", False) and start_sensor.get("depth", 100) < 15:
            self._last_valid_pos = start_pos_mm.copy()
            self._last_valid_euler = self._bridge._adapter._get_euler_deg().copy()
        else:
            # Snap failed — fallback will be start position
            self._last_valid_pos = None
            self._last_valid_euler = None

        # ═══ 6) Snap goal to surface ═══
        goal_pos = goal_pose_mm[:3].copy()

        agent_pos_backup = self._bridge._adapter._get_pos_mj_mm().copy()
        agent_euler_backup = self._bridge._adapter._get_euler_deg().copy()

        # Use mesh center if available, otherwise default
        if self._bridge._adapter._has_cad:
            obj_center = self._bridge._adapter._mj_center_mm
        else:
            obj_center = np.array([0.0, 1500.0, 0.0])

        to_obj = obj_center - goal_pos
        to_obj_len = float(np.linalg.norm(to_obj))
        if to_obj_len > 1e-8:
            to_obj_dir = to_obj / to_obj_len
        else:
            to_obj_dir = np.array([0, 0, -1.0])

        goal_euler = self._bridge._adapter._look_at_direction(to_obj_dir)
        self._bridge._adapter._set_pose_mj_mm(goal_pos, goal_euler)

        self._bridge._adapter._snap_max_dist = 200.0
        goal_snap_ok = self._bridge._adapter._snap_to_surface()
        self._bridge._adapter._snap_max_dist = original_snap

        if goal_snap_ok:
            goal_surface_pos = (
                self._bridge._adapter._get_pos_mj_mm().copy()
            )
            goal_surface_euler = (
                self._bridge._adapter._get_euler_deg().copy()
            )
        else:
            goal_surface_pos = goal_pos
            goal_surface_euler = goal_euler

        goal_pose_mm_surface = goal_pose_mm.copy()
        goal_pose_mm_surface[:3] = goal_surface_pos
        goal_pose_mm_surface[3:6] = goal_surface_euler

        # Restore agent position
        self._bridge._adapter._set_pose_mj_mm(
            agent_pos_backup, agent_euler_backup
        )

        self._bridge._adapter._snap_max_dist = 35.0
        self._bridge._adapter._snap_to_surface()
        self._bridge._adapter._snap_max_dist = original_snap

        start_pos_mm = self._bridge._adapter._get_pos_mj_mm()
        start_sensor = self._bridge._adapter.get_sensor_data()

        self._rl_goal_pose_mm = goal_pose_mm_surface.copy()

        logger.info(
            "  goal snap: ok=%s monty=[%.1f,%.1f,%.1f] "
            "surface=[%.1f,%.1f,%.1f]",
            goal_snap_ok, *goal_pos, *goal_surface_pos,
        )

        # ═══ 7) Set RL goal and start navigation ═══
        self._controller.set_new_goal(
            goal_pose_mm_surface, start_pos_mm
        )
        self._bridge._adapter.set_goal(goal_pose_mm_surface)

        if self._manager:
            self._manager.arbitrator.start_episode(level=0)

        dist = float(np.linalg.norm(
            goal_pose_mm_surface[:3] - start_pos_mm
        ))

        self._current_poses = [
            self._bridge._adapter.get_pose().copy()
        ]
        self._action_explanations = []
        self._action_short_labels = []
        self._start_distance = dist

        logger.info(
            "RLGoalPolicy: navigation started\n"
            "  monty_start=[%.1f, %.1f, %.1f]mm\n"
            "  rl_start   =[%.1f, %.1f, %.1f]mm "
            "(depth=%.1f, on_obj=%s)\n"
            "  monty_goal =[%.1f, %.1f, %.1f]mm\n"
            "  rl_goal    =[%.1f, %.1f, %.1f]mm\n"
            "  dist=%.1fmm",
            *self._monty_start_pos_mm,
            *start_pos_mm,
            start_sensor.get("depth", -1),
            start_sensor.get("on_object", False),
            *self._monty_goal_pose_mm[:3],
            *goal_pose_mm_surface[:3],
            dist,
        )

        # Reset directed exploration state
        self._last_observe_pos = None
        self._last_observe_step = 0
        self._last_observe_normal = None
        self._last_observe_k1 = None
        self._stuck_counter = 0
        self._directed_observe_count = 0

        return self._navigation_step(state, percept)

    def _navigation_step(self, state, percept):
        # ═══ Restore after observation lift ═══
        if getattr(self, '_lifted_for_observation', False):
            self._bridge._adapter._set_pose_mj_mm(
                self._pre_lift_pos, self._pre_lift_euler
            )
            self._lifted_for_observation = False

        self._nav_steps += 1

        current_pose_mm = self._bridge._adapter.get_pose()
        sensor_data = self._bridge._adapter.get_sensor_data()

        rl_state = self._controller._compute_state(current_pose_mm, sensor_data)

        if self._manager:
            debug_info = self._controller.get_state_debug_info(
                rl_state, current_pose_mm, sensor_data,
            )
            action_type, action_params, source, q_values, confidence_info = self._manager.get_action(
                rl_state, current_pose_mm, sensor_data,
            )
            action_idx = sac_to_discrete(action_type, action_params)

            post_sensor_data = self._bridge.execute_continuous_action(
                action_type, action_params,
            )
            # ═══ Track last valid on-surface position ═══
            post_sensor_check = self._bridge._adapter.get_sensor_data()
            if (post_sensor_check.get("on_object", False)
                    and post_sensor_check.get("depth", 100) < 15
                    and not post_sensor_check.get("passed_through", False)):
                self._last_valid_pos = self._bridge._adapter._get_pos_mj_mm().copy()
                self._last_valid_euler = self._bridge._adapter._get_euler_deg().copy()

            # Per-step logging
            type_names = ExperienceExtractor.get_type_names()
            act_name = type_names.get(action_type, f"type_{action_type}")

            # Full debug (actions.txt)
            params_str = ExperienceExtractor.format_action_params(
                action_type, action_params
            )
            act_full = (
                f"{act_name}({params_str})" if params_str
                else act_name
            )

            adapter_pos = self._bridge._adapter.get_pose()
            self._current_poses.append(adapter_pos.copy())

            rl_goal = self._rl_goal_pose_mm
            dist_to_goal = float(np.linalg.norm(
                rl_goal[:3] - adapter_pos[:3]
            ))

            self._action_explanations.append(
                f"{act_full} {debug_info} | {source}"
            )
            self._action_short_labels.append(
                f"Step {self._nav_steps:03d} | dist={dist_to_goal:.1f}mm | {act_name}"
            )

            if self._enable_learning:
                post_pose_mm = self._bridge._adapter.get_pose()
                _, done, td_debug = self._controller.update_only(
                    post_pose_mm, post_sensor_data, action_idx,
                )
                if done:
                    return self._finish_navigation()

                # ═══ Early termination: stuck detection ═══
                if self._nav_steps >= 30:  # minimum steps before checking
                    efficiency = self._controller._compute_movement_efficiency(window=20)
                    # is_stuck = self._controller._is_crawl_to_edge_stuck(window=30)
                    
                    if efficiency < 0.1:
                        logger.info("RLGoalPolicy: early termination — stuck ")
                        return self._finish_navigation("stuck")

        else:
            action_name, _ = self._controller.step(
                current_pose_mm, sensor_data,
            )
            if action_name is None:
                return self._finish_navigation()

            action_idx = self._controller._last_action
            post_sensor_data = self._bridge.execute_discrete_action(
                action_idx, self._controller.action_space,
            )
            # ═══ Track last valid on-surface position ═══
            post_sensor_check = self._bridge._adapter.get_sensor_data()
            if (post_sensor_check.get("on_object", False)
                    and post_sensor_check.get("depth", 100) < 15
                    and not post_sensor_check.get("passed_through", False)):
                self._last_valid_pos = self._bridge._adapter._get_pos_mj_mm().copy()
                self._last_valid_euler = self._bridge._adapter._get_euler_deg().copy()

        if self._nav_steps >= self._max_nav_steps:
            if self._controller.is_active:
                post_pose = self._bridge._adapter.get_pose()
                self._controller._on_episode_done(
                    self._controller._compute_state(post_pose, post_sensor_data),
                    "timeout",
                )
            return self._finish_navigation()

        # ═══ Directed exploration: lift for Monty observation ═══
        if self._observe_every_n_steps > 0 and self._should_observe():
            self._pre_lift_pos = self._bridge._adapter._get_pos_mj_mm().copy()
            self._pre_lift_euler = self._bridge._adapter._get_euler_deg().copy()

            rot_mat = Rot.from_euler("xyz", self._pre_lift_euler, degrees=True)
            backward = -rot_mat.apply([0, 0, -1])
            lifted_pos = self._pre_lift_pos + backward * 23.0
            self._bridge._adapter._set_pose_mj_mm(lifted_pos, self._pre_lift_euler)
            self._lifted_for_observation = True

            actual_pos = self._bridge._adapter._get_pos_mj_mm()
            logger.info(
                "DIRECTED_EXPLORATION: nav_step=%d, lifted_pos=[%.1f,%.1f,%.1f], "
                "actual_mj_pos=[%.1f,%.1f,%.1f], trigger=adaptive",
                self._nav_steps, *lifted_pos, *actual_pos,
            )

            return MotorPolicyResult(
                actions=[],
                motor_only_step=False,
                status=PolicyStatus.IN_PROGRESS,
            )

        return MotorPolicyResult(
            actions=[],
            motor_only_step=True,
            status=PolicyStatus.IN_PROGRESS,
        )
    
    def _should_observe(self) -> bool:
        """Decide whether to send observation to LM.

        Strategy: quality over quantity.
        - Budget: max observations per navigation episode
        - High-value triggers: edge transitions, large displacement
        - Filters: redundancy, minimum movement, surface quality
        """
        if self._rl_goal_pose_mm is None:
            return False

        # ═══ Budget check ═══
        max_observations = 10
        if self._directed_observe_count >= max_observations:
            return False

        sensor_data = self._bridge._adapter.get_sensor_data()
        current_pos = self._bridge._adapter._get_pos_mj_mm()

        # ═══ Filter: Must be on object with good depth ═══
        if not sensor_data.get("on_object", False):
            return False
        depth = sensor_data.get("depth", -1)
        if depth < 0 or depth > 15:
            return False

        # ═══ First observation: always valuable ═══
        if self._last_observe_pos is None:
            if self._nav_steps >= 5:
                logger.info(
                    "OBSERVE_TRIGGER: first observation at step %d",
                    self._nav_steps,
                )
                current_normal = self._get_current_normal(sensor_data)
                self._update_observe_state(
                    current_pos, current_normal, sensor_data
                )
                return True
            return False

        # ═══ Compute displacement since last observation ═══
        displacement = float(np.linalg.norm(
            current_pos[:3] - self._last_observe_pos[:3]
        ))

        # Filter: must have moved enough (avoid duplicates)
        if displacement < 5.0:
            return False

        # ═══ Get current normal ═══
        current_normal = self._get_current_normal(sensor_data)

        # ═══ Compute normal change ═══
        normal_change = 0.0
        if current_normal is not None and self._last_observe_normal is not None:
            dot = float(np.clip(
                np.dot(current_normal, self._last_observe_normal), -1, 1
            ))
            normal_change = 1.0 - abs(dot)

        # ═══ Trigger 1: Edge transition (high normal change) ═══
        if normal_change > 0.5:
            logger.info(
                "OBSERVE_TRIGGER: edge transition, normal_change=%.2f, "
                "displacement=%.1fmm at step %d",
                normal_change, displacement, self._nav_steps,
            )
            self._update_observe_state(
                current_pos, current_normal, sensor_data
            )
            return True

        # ═══ Trigger 2: Large displacement with some normal change ═══
        if displacement > 15.0 and normal_change > 0.1:
            logger.info(
                "OBSERVE_TRIGGER: large displacement=%.1fmm, "
                "normal_change=%.2f at step %d",
                displacement, normal_change, self._nav_steps,
            )
            self._update_observe_state(
                current_pos, current_normal, sensor_data
            )
            return True

        # ═══ Trigger 3: Curvature transition ═══
        current_k1 = sensor_data.get("k1", None)
        if (
            current_k1 is not None
            and self._last_observe_k1 is not None
            and displacement > 8.0
        ):
            k1_change = abs(current_k1 - self._last_observe_k1)
            if k1_change > 0.3:
                logger.info(
                    "OBSERVE_TRIGGER: curvature change=%.2f, "
                    "displacement=%.1fmm at step %d",
                    k1_change, displacement, self._nav_steps,
                )
                self._update_observe_state(
                    current_pos, current_normal, sensor_data
                )
                return True

        # ═══ Trigger 4: Safety interval (very sparse) ═══
        steps_since_last = self._nav_steps - self._last_observe_step
        if steps_since_last >= 20 and displacement > 12.0:
            if normal_change > 0.05 or displacement > 20.0:
                logger.info(
                    "OBSERVE_TRIGGER: safety interval, "
                    "displacement=%.1fmm, steps_since=%d at step %d",
                    displacement, steps_since_last, self._nav_steps,
                )
                self._update_observe_state(
                    current_pos, current_normal, sensor_data
                )
                return True

        return False

    def _update_observe_state(
        self,
        pos: np.ndarray,
        normal: Optional[np.ndarray],
        sensor_data: dict,
    ) -> None:
        """Update tracking state after deciding to observe."""
        self._last_observe_pos = pos.copy()
        self._last_observe_step = self._nav_steps
        self._directed_observe_count += 1
        if normal is not None:
            self._last_observe_normal = normal.copy()
        k1 = sensor_data.get("k1", None)
        if k1 is not None:
            self._last_observe_k1 = k1

    def _get_current_normal(self, sensor_data: dict) -> Optional[np.ndarray]:
        """Extract and normalize surface normal from sensor data."""
        raw_normal = sensor_data.get("point_normal", None)
        if raw_normal is None:
            return None
        normal = np.array(raw_normal, dtype=float)
        n_len = np.linalg.norm(normal)
        if n_len > 0.1:
            return normal / n_len
        return None
    
    def _finish_navigation(self, monty_reason=None):
        success = False
        termination = "unknown"
        self._total_nav_episodes += 1

        prev_goals = self._prev_goals_reached
        current_goals = self._controller._total_goals_reached
        if current_goals > prev_goals:
            success = True
            termination = "goal_reached"
        elif self._nav_steps >= self._max_nav_steps:
            termination = "timeout"
        elif not self._controller.is_active:
            termination = "collision"
        self._prev_goals_reached = current_goals

        if monty_reason is not None:
            termination = termination + " _monty_ " + monty_reason
            if monty_reason == "correct":
                success = True
            
        if self._manager:
            transitions = self._controller._episode_transitions.copy()
            self._manager.on_episode_complete(
                success=success, transitions=transitions,
            )
            self._manager.arbitrator.on_episode_end(success)

            # Periodic checkpoint (adapt dir, never overwrites base)
            if (
                self._enable_learning
                and self._save_every_n_episodes > 0
                and self._total_nav_episodes % self._save_every_n_episodes == 0
            ):
                self._controller.save(self._adapt_q_dir)
                if self._manager.sac_trainer is not None:
                    self._manager.sac_trainer.save(self._adapt_sac_dir)
                logger.info(
                    "Adapt checkpoint saved at episode %d → %s",
                    self._total_nav_episodes, self._adapt_q_dir,
                )
                # save adaptive log
                adapt_log = self._manager.arbitrator.get_stats()
                log_path = self._log_dir / f"adaptive_log_{self._total_nav_episodes}.json"
                with log_path.open("w") as f:
                    json.dump(adapt_log, f, indent=2)

        # Compute final distance
        rl_goal = (
            self._rl_goal_pose_mm
            if self._rl_goal_pose_mm is not None
            else np.zeros(6)
        )
        final_pos = self._bridge._adapter.get_pose()[:3]
        final_dist = float(np.linalg.norm(rl_goal[:3] - final_pos))

        logger.info(
            "RLGoalPolicy ep %d [%s]: %s after %d steps, "
            "dist %.1f→%.1fmm",
            self._total_nav_episodes, self._current_object_name,
            termination, self._nav_steps,
            self._start_distance, final_dist,
        )

        # ═══ Build enriched header for actions.txt ═══
        actions_header_lines = [
            f"source: monty_integration",
            f"Object: {self._current_object_name}",
            f"Result: {termination}",
            f"Steps: {self._nav_steps}",
            f"RL Goal (surface): {rl_goal.tolist()}",
        ]
        if self._monty_goal_pose_mm is not None:
            actions_header_lines.append(
                f"Monty Goal (original): "
                f"{self._monty_goal_pose_mm.tolist()}"
            )
        actions_header_lines.extend([
            f"Start distance: {self._start_distance:.1f}mm",
            f"End distance: {final_dist:.1f}mm",
            f"",
            f"=== Coordinate Debug ===",
            f"Adapter object center: "
            f"{self._bridge._adapter._mj_center_mm.round(1).tolist()}",
            f"Adapter object extents: "
            f"{self._bridge._adapter._mj_extents_mm.round(1).tolist()}",
            f"Adapter agent final pos: "
            f"{self._bridge._adapter._get_pos_mj_mm().round(1).tolist()}",
        ])
        final_sd = self._bridge._adapter.get_sensor_data()
        actions_header_lines.extend([
            f"Adapter agent final depth: "
            f"{final_sd.get('depth', -1):.1f}mm",
            f"Adapter agent on_object: "
            f"{final_sd.get('on_object', False)}",
        ])
        if len(self._current_poses) > 0:
            actions_header_lines.append(
                f"First adapter pos: "
                f"{np.array(self._current_poses[0][:3]).round(1).tolist()}"
            )
        if len(self._current_poses) > 1:
            actions_header_lines.append(
                f"Last adapter pos: "
                f"{np.array(self._current_poses[-1][:3]).round(1).tolist()}"
            )
        if self._monty_start_pos_mm is not None:
            actions_header_lines.extend([
                f"",
                f"=== Monty Original ===",
                f"Monty agent pos (mm): "
                f"{self._monty_start_pos_mm.round(1).tolist()}",
            ])
        if self._monty_goal_pose_mm is not None:
            actions_header_lines.append(
                f"Monty goal pos (mm): "
                f"{self._monty_goal_pose_mm[:3].round(1).tolist()}"
            )
        actions_header = "\n".join(actions_header_lines)

        # Episode log
        ep_entry = {
            "episode": self._total_nav_episodes,
            "object": self._current_object_name,
            "success": success,
            "termination": termination,
            "steps": self._nav_steps,
            "start_distance": round(self._start_distance, 1),
            "final_distance": round(final_dist, 1),
        }
        self._episode_log.append(ep_entry)

        log_path = self._log_dir / "episode_log.json"
        with log_path.open("w") as f:
            json.dump(self._episode_log, f, indent=2)

        # Visualizer (single source of truth for actions.txt)
        if self._visualizer is not None:
            try:
                viz_result = termination

                self._visualizer.save_episode(
                    env=self._bridge._adapter,
                    episode=self._total_nav_episodes - 1,
                    level=0,
                    result=viz_result,
                    goal_pose=rl_goal,
                    poses=self._current_poses,
                    actions=self._action_explanations,
                    actions_short=self._action_short_labels,
                    extra_info={
                        "source": "monty_integration",
                        "object": self._current_object_name,
                    },
                    actions_header=actions_header,
                )
            except Exception as e:
                logger.warning("Visualizer failed: %s", e, exc_info=True)

        # ═══ Return agent to Monty position ═══
        if success and termination == "goal_reached":
            # Success: move agent to Monty goal position (30mm from surface)
            if self._monty_goal_pose_mm is not None:
                final_pos_mm = self._monty_goal_pose_mm[:3]
                final_euler = self._monty_goal_pose_mm[3:6]
                observe = True
            else:
                final_pos_mm = self._monty_start_pos_mm
                final_euler = self._monty_start_euler
                observe = False
        else:
            # Failure (timeout / collision / monty early termination).
            # Try positions in priority order:
            #   1. Current position (if valid on-surface)
            #   2. Last known valid position (tracked during navigation)
            #   3. Start position (safe fallback, no observation)

            observe = False
            final_pos_mm = self._monty_start_pos_mm
            final_euler = self._monty_start_euler
            fallback_source = "start"

            # Priority 1: current position
            current_pos = self._bridge._adapter._get_pos_mj_mm()
            current_euler = self._bridge._adapter._get_euler_deg()
            current_sensor = self._bridge._adapter.get_sensor_data()

            if (current_sensor.get("on_object", False)
                    and current_sensor.get("depth", 100) < 15):
                final_pos_mm = current_pos
                final_euler = current_euler
                observe = True
                fallback_source = "current"

            # Priority 2: last valid on-surface position
            elif self._last_valid_pos is not None:
                final_pos_mm = self._last_valid_pos
                final_euler = self._last_valid_euler
                observe = True
                fallback_source = "last_valid"

            # Lift 23mm backward for Monty observation
            if observe:
                rot_mat = Rot.from_euler("xyz", final_euler, degrees=True)
                backward = -rot_mat.apply([0, 0, -1])
                lifted_pos = final_pos_mm + backward * 23.0

                logger.info(
                    "RLGoalPolicy: %s, observing from %s "
                    "pos=[%.1f,%.1f,%.1f]",
                    termination, fallback_source, *final_pos_mm,
                )
                final_pos_mm = lifted_pos
            else:
                logger.info(
                    "RLGoalPolicy: %s, no valid surface position, "
                    "returning to start",
                    termination,
                )

        rot = Rot.from_euler("xyz", final_euler, degrees=True)
        q = rot.as_quat()
        final_quat = qt.quaternion(q[3], q[0], q[1], q[2])

        actions = [
            SetAgentPose(
                agent_id=self._agent_id,
                location=tuple(final_pos_mm / 1000.0),
                rotation_quat=final_quat,
            ),
            SetSensorRotation(
                agent_id=self._agent_id,
                rotation_quat=qt.one,
            ),
        ]
        
        # ═══ NEW: Re-enable GSG goal generation ═══
        self._set_gsg_navigation_active(False)

        self._nav_active = False
        self._current_goal = None
        self._last_termination = termination
        self._monty_goal_pose_mm = None
        self._rl_goal_pose_mm = None

        return MotorPolicyResult(
            actions=actions,
            motor_only_step=not observe,
            status=PolicyStatus.READY,
        )

    def _set_gsg_navigation_active(self, active: bool) -> None:
        """Set GSG navigation_active flag to suppress/enable goal generation.

        During RL navigation, GSG should not generate new hypothesis-testing
        goals because:
        1. They would be ignored by RLPolicySelector (navigation in progress)
        2. They would be logged as "attempted" with incorrect achieved status
        3. Evidence updates from directed exploration still happen normally

        Args:
            active: True to suppress GSG goals, False to re-enable.
        """
        if self._experiment_ref is None:
            return
        try:
            for lm in self._experiment_ref.model.learning_modules:
                if hasattr(lm, 'gsg') and lm.gsg is not None:
                    lm.gsg.navigation_active = active
                    logger.debug(
                        "GSG navigation_active=%s for LM %s",
                        active, lm.learning_module_id,
                    )
        except (AttributeError, TypeError) as e:
            logger.debug("Could not set GSG navigation_active: %s", e)

    def set_adapter(self, adapter: "MuJoCoEnvAdapter") -> None:
        """Deferred wiring: connect to a live MuJoCo environment.

        Called by ``MontyRLExperiment._wire_rl_adapter`` after the
        environment is created. Before this call, the policy cannot
        navigate (``self._bridge`` is None).

        Args:
            adapter: The MuJoCo environment adapter.
        """
        self._bridge = MontyRLBridge(
            self._agent_id, self._rl_config, adapter
        )
        logger.info(
            "RLGoalPolicy: adapter wired, bridge=%s", self._bridge
        )
