"""MontyRLExperiment: Monty experiment with RL navigation.

Extends MontyObjectRecognitionExperiment with deferred wiring of the
MuJoCoEnvAdapter to RLGoalPolicy.

The RL controller, manager, and visualizer are fully initialized in
RLGoalPolicy.__init__ (during Hydra instantiation). Only the adapter
and experiment ref require the live environment and are wired here.

Timing contract
---------------
1. ``__init__`` — Hydra instantiates config. RLGoalPolicy loads
   controller, creates manager, resolves model paths.
2. ``setup_experiment`` (via ``__enter__``) — creates environment,
   then calls ``_wire_rl_adapter`` to connect adapter + SAC + ref.
3. ``run`` — normal Monty experiment loop.
4. ``post_episode`` — collects RL metrics, finishes navigation if
   Monty terminated early.
5. ``close`` (via ``__exit__``) — tears down adapter.
"""

from __future__ import annotations

import csv
import logging
import os
from typing import Any
import torch

from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.experiments.object_recognition_experiments import (
    MontyObjectRecognitionExperiment,
)
from tbp.monty.integrations.hybrid_rl.mujoco_env_adapter import MuJoCoEnvAdapter
from tbp.monty.integrations.hybrid_rl.rl_goal_policy import RLGoalPolicy
from tbp.monty.integrations.hybrid_rl.rl_policy_selector import RLPolicySelector

logger = logging.getLogger(__name__)


class MontyRLExperiment(MontyObjectRecognitionExperiment):
    """Monty experiment with RL surface navigation."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self._rl_adapter: MuJoCoEnvAdapter | None = None

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def setup_experiment(self, config: dict[str, Any]) -> None:
        super().setup_experiment(config)
        self._wire_rl_adapter()

    def post_episode(self, steps) -> None:
        # Finish RL navigation if still active (Monty terminated early)
        rl_policy = self._find_rl_policy()
        if rl_policy is not None and rl_policy.is_navigating:
            perf = self._get_current_performance()
            rl_policy._finish_navigation(perf)

        super().post_episode(steps)
        
    def close(self) -> None:
        if self._rl_adapter is not None:
            self._rl_adapter.close()
            self._rl_adapter = None
        super().close()

    # ==================================================================
    # RL adapter wiring
    # ==================================================================

    def _wire_rl_adapter(self) -> None:
        """Connect RLGoalPolicy to the live MuJoCo environment.

        Controller, manager, and visualizer are already initialized
        in RLGoalPolicy.__init__. This method only wires:
        1. MuJoCoEnvAdapter (requires live env)
        2. Experiment ref (requires experiment instance)
        3. SAC model (adapt > base, requires manager)
        4. Force heuristic flag
        """
        rl_policy = self._find_rl_policy()
        if rl_policy is None:
            logger.info("No RLGoalPolicy found; skipping RL wiring.")
            return
        if self._rl_adapter is not None:
            logger.warning("RL adapter already wired; skipping.")
            return

        # 1. Create adapter
        adapter = MuJoCoEnvAdapter(
            external_sim=self.env,
            agent_id="agent_id_0",
            seed=self.config.get("seed", 42),
        )
        self._rl_adapter = adapter

        # 2. Wire adapter and experiment ref
        rl_policy.set_adapter(adapter)
        rl_policy.set_experiment_ref(self)

        # 3. Load SAC (adapt > base)
        self._load_sac(rl_policy)

        # 4. Force heuristic
        rl_config = rl_policy._rl_config
        if rl_config.get("force_heuristic", False):
            if rl_policy._manager is not None:
                rl_policy._manager.arbitrator._force_heuristic = True
                logger.info("Arbitrator: force_heuristic=True")

        logger.info("RL adapter wired.")

    def _find_rl_policy(self) -> RLGoalPolicy | None:
        selector = self.model.motor_system._policy_selector
        if isinstance(selector, RLPolicySelector):
            return selector._rl_goal
        if hasattr(selector, "_rl_goal"):
            policy = selector._rl_goal
            if isinstance(policy, RLGoalPolicy):
                return policy
        return None

    def _load_sac(self, rl_policy: RLGoalPolicy) -> None:
        """Load SAC model: adapt > base."""
        if rl_policy._manager is None:
            return

        try:
            from hybrid_rl.envs.surface.experience_extractor import (
                ExperienceExtractor,
            )
            from hybrid_rl.envs.surface.sac_trainer import PSACTrainer
            from tbp.monty.integrations.hybrid_rl.model_downloader import (
                ensure_models,
            )

            _, base_sac = ensure_models()
            num_types = len(ExperienceExtractor.get_type_names())
        except ImportError:
            logger.warning("hybrid_rl not available; skipping SAC load.")
            return

        # Already loaded adapt SAC in __init__?
        if rl_policy._manager.sac_trainer is not None:
            logger.info("SAC already loaded (from __init__).")
            return

        adapt_sac = rl_policy._rl_config.get("adapt_sac_dir", "")
        adapt_actor = os.path.join(adapt_sac, "sac_actor.pt") if adapt_sac else ""
        base_actor = os.path.join(base_sac, "sac_actor.pt")

        if adapt_sac and os.path.exists(adapt_actor):
            sac = PSACTrainer(num_types=num_types)
            sac.load(adapt_sac)
            rl_policy._manager.sac_trainer = sac
            logger.info("Loaded adapt SAC from %s", adapt_sac)
        elif os.path.exists(base_actor):
            sac = PSACTrainer(num_types=num_types)
            sac.load(base_sac)
            rl_policy._manager.sac_trainer = sac
            logger.info("Loaded base SAC from %s", base_sac)
        else:
            logger.info("No SAC model found; running without SAC.")

    # ==================================================================
    # Metric collection
    # ==================================================================

    def save_state_dir(self, output_dir=None):
        """Save state, skipping config (contains unpicklable RL objects)."""
        model_state_dict = self.model.state_dict()
        exp_state_dict = self.state_dict()
        output_dir = output_dir if output_dir is not None else self.output_dir
        output_dir.mkdir(exist_ok=True, parents=True)

        if (
            self.experiment_mode is ExperimentMode.EVAL
            and self.monty_logger.use_parallel_wandb_logging
        ):
            pass
        else:
            logger.info(f"saving model to {output_dir}")
            torch.save(model_state_dict, output_dir / "model.pt")
            torch.save(exp_state_dict, output_dir / "exp_state_dict.pt")
            # Skip config.pt — contains unpicklable RL objects (lambdas)
            logger.debug("Skipping config.pt save (RL objects not picklable)")

    def _get_current_performance(self) -> str:
        try:
            target = self.env_interface.primary_target
            target_object = target.get("object", "")
        except (AttributeError, TypeError, KeyError):
            target_object = ""

        for lm in self.model.learning_modules:
            if lm.terminal_state == "match":
                if (
                    lm.detected_object is not None
                    and target_object
                    and target_object in str(lm.detected_object)
                ):
                    return "correct"
                return "incorrect"
            if lm.terminal_state is not None:
                return str(lm.terminal_state)
            return "unknown"
        return "unknown"
