"""MuJoCo Environment Adapter for RL Goal Approach Controller.

MuJoCo-first environment. All runtime data in MuJoCo frame (mm).
CAD model (trimesh) used only at load time, converted to MuJoCo frame.

Coordinate frames:
    CAD frame: original mesh coordinates (mm), used by trimesh
    MuJoCo frame: after refpos/refquat/scale transform (mm for positions)
    
    All public API (get_pose, set_goal, sensor_data) uses MuJoCo frame in mm.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot
import os

import mujoco
from mujoco import mj_forward
from PIL import Image as _Image, ImageDraw as _ImageDraw, ImageFont as _ImageFont

from hybrid_rl.envs.surface.lightweight_env import LightweightEnv
from hybrid_rl.envs.surface.visualize_env import add_text_overlay

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════
MM_PER_M = 1000.0
NO_SURFACE_DEPTH_MM = 100.0
ON_OBJECT_DEPTH_MM = 3.0
SNAP_TARGET_DEPTH_MM = 2.0
SNAP_MAX_DIST_DEFAULT = 15.0

# ═══════════════════════════════════════════════════
# Monty imports
# ═══════════════════════════════════════════════════
from tbp.monty.frameworks.actions.actions import (
    MoveForward, MoveTangentially, OrientHorizontal,
    OrientVertical, SetAgentPose,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environment_utils.transforms import (
    DepthTo3DLocations, MissingToMaxDepth, TransformContext,
)
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.frameworks.utils.sensor_processing import (
    principal_curvatures, surface_normal_total_least_squares,
)
from tbp.monty.simulators.mujoco.agents import SurfaceAgent
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

_AGENT_ID = AgentID("rl_agent")
_SENSOR_ID = SensorID("depth_camera")
_DEFAULT_ZOOM = 10.0
_DEFAULT_HFOV = 90.0


class MuJoCoEnvAdapter:

    def __init__(
        self,
        mesh_path_mm: Optional[str] = None,
        mujoco_object_name: str = "",
        mujoco_data_path: str = "",
        sensor_resolution: Tuple[int, int] = (64, 64),
        zoom: float = _DEFAULT_ZOOM,
        hfov: float = _DEFAULT_HFOV,
        seed: Optional[int] = None,
        external_sim=None,
        agent_id: str = "rl_agent",
        snap_max_dist: float = SNAP_MAX_DIST_DEFAULT,
    ):
        self._agent_id_local = AgentID(agent_id)
        self._snap_max_dist = snap_max_dist

        if external_sim is not None:
            self._sensor_id_local = SensorID("patch")
        else:
            self._sensor_id_local = _SENSOR_ID

        self._sensor_w, self._sensor_h = sensor_resolution
        self._zoom = zoom
        self._hfov = hfov

        if seed is not None:
            np.random.seed(seed)

        # ═══ CAD vs no-CAD mode ═══
        self._has_cad = mesh_path_mm is not None
        self._mujoco_data_path_str = mujoco_data_path

        if self._has_cad:
            from tbp.monty.simulators.mujoco.objects import (
                load_object_metadata, ObjectMetadata,
            )
            metadata_path = (
                Path(mujoco_data_path) / mujoco_object_name / "metadata.json"
            )
            if metadata_path.exists():
                metadata = load_object_metadata(
                    metadata_path, mujoco_object_name
                )
            else:
                metadata = ObjectMetadata()

            self._mj_refpos = np.array(metadata.refpos, dtype=float)
            self._mj_refquat = np.array(metadata.refquat, dtype=float)
            self._mj_scale = np.array(metadata.scale, dtype=float)

            rw, rx, ry, rz = self._mj_refquat
            self._ref_rot = Rot.from_quat([rx, ry, rz, rw])
            self._ref_rot_inv = Rot.from_quat([-rx, -ry, -rz, rw])

            logger.info(
                "MuJoCo metadata: refpos=%s, refquat=%s, scale=%s",
                self._mj_refpos.tolist(),
                self._mj_refquat.tolist(),
                self._mj_scale.tolist(),
            )

            self._cad_mesh = trimesh.load(mesh_path_mm, force="mesh")
            if isinstance(self._cad_mesh, trimesh.Scene):
                self._cad_mesh = trimesh.util.concatenate(
                    list(self._cad_mesh.geometry.values())
                )

            cad_center_mm = np.array(self._cad_mesh.centroid, dtype=float)
            self._mj_center_mm = self._pos_cad_to_mj_mm(cad_center_mm)

            cad_bounds_min = self._cad_mesh.bounds[0]
            cad_bounds_max = self._cad_mesh.bounds[1]
            mj_corners = np.array([
                self._pos_cad_to_mj_mm(np.array([x, y, z]))
                for x in [cad_bounds_min[0], cad_bounds_max[0]]
                for y in [cad_bounds_min[1], cad_bounds_max[1]]
                for z in [cad_bounds_min[2], cad_bounds_max[2]]
            ])
            self._mj_extents_mm = (
                mj_corners.max(axis=0) - mj_corners.min(axis=0)
            )

            self._compute_up_direction_mj()
            self.mesh = self._cad_mesh

        else:
            assert external_sim is not None, (
                "mesh_path_mm is required when external_sim is not provided"
            )
            self._cad_mesh = None
            self.mesh = None

            self._mj_refpos = np.zeros(3)
            self._mj_refquat = np.array([1.0, 0.0, 0.0, 0.0])
            self._mj_scale = np.ones(3)
            self._ref_rot = Rot.identity()
            self._ref_rot_inv = Rot.identity()

            self._mj_center_mm = np.zeros(3)
            self._mj_extents_mm = np.array([100.0, 100.0, 100.0])
            self.up_direction = np.array([0.0, 1.0, 0.0])
            self.up_sign = 1.0
            self.height_axis = 1
            self.open_edge_height = 0.0
            self._bottom_height_mj = 0.0

            logger.info("MuJoCo adapter: no-CAD mode (shared simulator)")

        # ═══ MuJoCo simulator ═══
        if external_sim is not None:
            self._sim = external_sim
            self._owns_sim = False
        else:
            assert self._has_cad, "Standalone simulator requires mesh_path_mm"
            res = Resolution2D(width=self._sensor_w, height=self._sensor_h)
            sensor_configs = {
                _SENSOR_ID: SensorConfig(
                    resolution=res, zoom=zoom, semantic=True,
                )
            }
            agent_factory = partial(
                SurfaceAgent,
                agent_id=self._agent_id_local,
                sensor_configs=sensor_configs,
            )
            self._sim = MuJoCoSimulator(
                agents=[agent_factory], data_path=mujoco_data_path,
            )
            self._sim.add_object(mujoco_object_name)
            self._sim.model.vis.global_.offwidth = 256
            self._sim.model.vis.global_.offheight = 256
            self._owns_sim = True

        logger.info(
            "MuJoCo initialized: object='%s', has_cad=%s",
            mujoco_object_name, self._has_cad,
        )

        # ═══ Monty transforms ═══
        self._missing_to_max = MissingToMaxDepth(
            agent_id=self._agent_id_local, max_depth=1.0, threshold=0.0,
        )
        self._depth_to_3d = DepthTo3DLocations(
            agent_id=self._agent_id_local,
            sensor_ids=[self._sensor_id_local],
            resolutions=[(self._sensor_h, self._sensor_w)],
            zooms=[zoom],
            hfov=[hfov],
            world_coord=True,
            get_all_points=True,
            use_semantic_sensor=False,
        )

        # ═══ Episode state ═══
        self._current_goal: Optional[np.ndarray] = None
        self._current_goal_cad: Optional[np.ndarray] = None
        self._goal_normal_mj: Optional[List[float]] = None
        self._passed_through = False
        self._detach_had_collision = False
        self._edge_traversed = False
        self._last_detach_sub_steps = 1
        self._prev_normal: Optional[List[float]] = None

        # ═══ Scene renderer ═══
        self._scene_renderer = None
        self._scene_res = (256, 256)
        self._last_snap_debug = ""
        self._wall_side_debug = ""

        # ═══ NEW: MeshSurfaceSnapper (lazy init) ═══
        self._snapper = None

    def _compute_up_direction_from_mesh(self):
        """Compute up direction from current mesh (MJ or CAD frame)."""
        if self._mj_mesh is not None:
            mesh = self._mj_mesh
        elif self._cad_mesh is not None:
            mesh = self._cad_mesh
        else:
            return

        # Use same logic as LightweightEnv._compute_up_direction
        temp = object.__new__(LightweightEnv)
        temp.mesh = mesh
        temp._compute_up_direction()

        self.up_direction = temp.up_direction.copy()
        self.height_axis = temp.height_axis
        self.up_sign = temp.up_sign
        self.open_edge_height = temp.open_edge_height

        # Bottom height
        h = self.height_axis
        if self.up_sign > 0:
            self._bottom_height_mj = float(mesh.bounds[0][h])
        else:
            self._bottom_height_mj = float(mesh.bounds[1][h])

        logger.info(
            "up_direction=%s, height_axis=%d, up_sign=%.0f, "
            "open_edge=%.1f, bottom=%.1f",
            self.up_direction.tolist(),
            self.height_axis, self.up_sign,
            self.open_edge_height, self._bottom_height_mj,
        )

    def update_object(
        self,
        mujoco_object_name: str,
        mesh_name: Optional[str] = None,
        mesh_path: Optional[str] = None,  # kept for CAD fallback
        mesh_units: str = "mm",
    ):
        """Update mesh when object changes between episodes.
        
        Extracts mesh directly from MuJoCo (preferred).
        Falls back to CAD file if MuJoCo extraction fails.
        """
        self._snapper = None
        self._mesh_name = mesh_name

        # ═══ Try to extract mesh from MuJoCo (preferred) ═══
        # Search for geom by object name
        mj_mesh = None
        geom_name = None
        for i in range(self._sim.model.ngeom):
            name = mujoco.mj_id2name(
                self._sim.model, mujoco.mjtObj.mjOBJ_GEOM, i
            )
            if name and mujoco_object_name in name:
                geom_name = name
                mj_mesh = self._extract_mj_mesh(name)
                if mj_mesh is not None:
                    break

        if mj_mesh is not None:
            # MJ mesh extracted — works in MJ world frame (mm)
            self._mj_mesh = mj_mesh
            self._snapper_frame = "mj"  # snapper works in MJ frame
            self._has_cad = True
            self.mesh = mj_mesh

            # Update center/extents from mesh
            self._mj_center_mm = np.array(mj_mesh.centroid, dtype=float)
            bounds = mj_mesh.bounds
            self._mj_extents_mm = bounds[1] - bounds[0]

            logger.info(
                "update_object: using MJ mesh '%s', "
                "center=%s, extents=%s",
                geom_name,
                self._mj_center_mm.round(1).tolist(),
                self._mj_extents_mm.round(1).tolist(),
            )

        elif mesh_path and os.path.exists(mesh_path):
            # Fallback: load CAD mesh (for standalone mode)
            self._cad_mesh = trimesh.load(mesh_path, force="mesh")
            if isinstance(self._cad_mesh, trimesh.Scene):
                self._cad_mesh = trimesh.util.concatenate(
                    list(self._cad_mesh.geometry.values())
                )
            if mesh_units == "m":
                self._cad_mesh.apply_scale(MM_PER_M)
            self._mj_mesh = None
            self._snapper_frame = "cad"
            self._has_cad = True
            self.mesh = self._cad_mesh
            logger.info("update_object: using CAD mesh (fallback)")

        else:
            self._mj_mesh = None
            self._has_cad = False
            logger.warning("update_object: no mesh available")
            return

        # Recompute up direction
        self._compute_up_direction_from_mesh()

    # ═══════════════════════════════════════════════════
    # Coordinate conversion
    # ═══════════════════════════════════════════════════

    def _pos_cad_to_mj_m(self, pos_cad_mm: np.ndarray) -> np.ndarray:
        """CAD mm → MuJoCo meters."""
        pos_m = pos_cad_mm / MM_PER_M
        pos_shifted = pos_m - self._mj_refpos
        pos_rotated = self._ref_rot_inv.apply(pos_shifted)
        return pos_rotated * self._mj_scale

    def _pos_cad_to_mj_mm(self, pos_cad_mm: np.ndarray) -> np.ndarray:
        """CAD mm → MuJoCo mm."""
        return self._pos_cad_to_mj_m(pos_cad_mm) * MM_PER_M

    def _dir_cad_to_mj(self, dir_cad: np.ndarray) -> np.ndarray:
        """Direction CAD → MuJoCo (rotation only)."""
        return self._ref_rot_inv.apply(dir_cad)

    def _dir_mj_to_cad(self, dir_mj: np.ndarray) -> np.ndarray:
        """Direction MuJoCo → CAD."""
        return self._ref_rot.apply(dir_mj)

    def _pos_mj_mm_to_cad_mm(self, pos_mj_mm: np.ndarray) -> np.ndarray:
        """MuJoCo mm → CAD mm."""
        pos_mj_m = pos_mj_mm / MM_PER_M
        pos_unscaled = pos_mj_m / self._mj_scale
        pos_unrotated = self._ref_rot.apply(pos_unscaled)
        pos_cad_m = pos_unrotated + self._mj_refpos
        return pos_cad_m * MM_PER_M

    # ═══════════════════════════════════════════════════
    # Up direction (CAD → MuJoCo)
    # ═══════════════════════════════════════════════════

    def _compute_up_direction_mj(self):
        """Compute up direction in MuJoCo frame."""
        temp = object.__new__(LightweightEnv)
        temp.mesh = self._cad_mesh
        temp._compute_up_direction()

        self.up_direction = self._dir_cad_to_mj(temp.up_direction)
        self.up_direction /= (np.linalg.norm(self.up_direction) + 1e-12)
        self.height_axis = int(np.argmax(np.abs(self.up_direction)))
        self.up_sign = float(np.sign(self.up_direction[self.height_axis]))

        cad_edge = temp.open_edge_height
        edge_point_cad = np.zeros(3)
        edge_point_cad[temp.height_axis] = cad_edge
        edge_point_mj = self._pos_cad_to_mj_mm(edge_point_cad)
        self.open_edge_height = edge_point_mj[self.height_axis]

        # Cache CAD-frame up params for snapper
        self._cad_up_direction = temp.up_direction.copy()
        self._cad_height_axis = temp.height_axis
        self._cad_up_sign = temp.up_sign
        self._cad_open_edge_height = temp.open_edge_height

        cad_bounds = self._cad_mesh.bounds
        mj_corners = np.array([
            self._pos_cad_to_mj_mm(np.array([x, y, z]))
            for x in [cad_bounds[0][0], cad_bounds[1][0]]
            for y in [cad_bounds[0][1], cad_bounds[1][1]]
            for z in [cad_bounds[0][2], cad_bounds[1][2]]
        ])
        h = self.height_axis
        if self.up_sign > 0:
            self._bottom_height_mj = float(mj_corners.min(axis=0)[h])
        else:
            self._bottom_height_mj = float(mj_corners.max(axis=0)[h])

    # ═══════════════════════════════════════════════════
    # Runtime object discovery (no CAD)
    # ═══════════════════════════════════════════════════

    def discover_object(self, hint_pos_mm: Optional[np.ndarray] = None):
        """Discover object geometry via MuJoCo ray cast. No CAD needed."""
        if hint_pos_mm is None:
            hint_pos_mm = self._get_pos_mj_mm()

        self._mj_center_mm = self._estimate_center_runtime(hint_pos_mm)
        self._mj_extents_mm = self._estimate_extents_runtime()
        self._estimate_up_direction_runtime()
        self._estimate_open_edge_runtime()

        logger.info(
            "Object discovered: center=%s, extents=%s, up=%s, "
            "edge_h=%.1f, bottom_h=%.1f",
            self._mj_center_mm.round(1).tolist(),
            self._mj_extents_mm.round(1).tolist(),
            self.up_direction.tolist(),
            self.open_edge_height,
            self._bottom_height_mj,
        )

    def _estimate_center_runtime(
        self, hint_pos_mm: np.ndarray
    ) -> np.ndarray:
        """Estimate object center via opposing ray casts."""
        center = hint_pos_mm.copy()
        far_dist = 500.0

        for _iteration in range(3):
            new_center = center.copy()
            for axis in range(3):
                hit_positions = []
                for sign in [1.0, -1.0]:
                    origin = center.copy()
                    origin[axis] += sign * far_dist
                    direction = np.zeros(3)
                    direction[axis] = -sign
                    hit = self._mj_ray_cast(origin, direction)
                    if 0 < hit < far_dist * 2:
                        hit_pos = origin[axis] + (-sign) * hit
                        hit_positions.append(hit_pos)
                if len(hit_positions) == 2:
                    new_center[axis] = (
                        hit_positions[0] + hit_positions[1]
                    ) / 2.0
            center = new_center
        return center

    def _estimate_up_direction_runtime(self) -> None:
        """Estimate up direction from MuJoCo gravity vector."""
        try:
            gravity = self._sim.model.opt.gravity
            g_norm = np.linalg.norm(gravity)
            if g_norm > 1e-6:
                self.up_direction = -gravity / g_norm
            else:
                self.up_direction = np.array([0.0, 1.0, 0.0])
        except (AttributeError, Exception):
            self.up_direction = np.array([0.0, 1.0, 0.0])

        self.height_axis = int(np.argmax(np.abs(self.up_direction)))
        self.up_sign = float(np.sign(self.up_direction[self.height_axis]))

    def _estimate_open_edge_runtime(self) -> None:
        """Estimate open edge height and bottom via vertical ray cast scan."""
        h = self.height_axis
        center = self._mj_center_mm
        half_h = self._mj_extents_mm[h] / 2.0
        horiz_axes = [a for a in range(3) if a != h]

        n_probes = 30
        top = center[h] + half_h * self.up_sign
        bottom = center[h] - half_h * self.up_sign
        open_edge = top

        for i in range(n_probes):
            frac = i / (n_probes - 1)
            probe_height = top + (bottom - top) * frac
            any_hit = False
            for ax in horiz_axes:
                for sign in [1.0, -1.0]:
                    origin = center.copy()
                    origin[h] = probe_height
                    origin[ax] += sign * 300.0
                    direction = np.zeros(3)
                    direction[ax] = -sign
                    hit = self._mj_ray_cast(origin, direction)
                    if 0 < hit < 600.0:
                        any_hit = True
                        break
                if any_hit:
                    break
            if any_hit:
                open_edge = probe_height
                break

        self.open_edge_height = open_edge

        if self.up_sign > 0:
            self._bottom_height_mj = center[h] - half_h
        else:
            self._bottom_height_mj = center[h] + half_h

    # ═══════════════════════════════════════════════════
    # Helpers
    # ═══════════════════════════════════════════════════

    def _mj_ray_cast(
        self, origin_mj_mm: np.ndarray, direction: np.ndarray
    ) -> float:
        """MuJoCo ray cast. Returns hit distance in mm, or -1."""
        origin_m = origin_mj_mm / MM_PER_M
        direction = np.array(direction, dtype=np.float64)
        d_len = np.linalg.norm(direction)
        if d_len < 1e-12:
            return -1.0
        direction = direction / d_len

        geomid = np.array([-1], dtype=np.int32)
        hit_dist = mujoco.mj_ray(
            self._sim.model, self._sim.data,
            origin_m, direction, None, 1, -1, geomid,
        )
        if hit_dist < 0:
            return -1.0
        return float(hit_dist) * MM_PER_M

    @staticmethod
    def _normalize_euler(angles):
        return (np.array(angles, dtype=float) + 180.0) % 360.0 - 180.0

    @staticmethod
    def _quat_wxyz_to_euler(qw, qx, qy, qz) -> np.ndarray:
        return Rot.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=True)

    def _look_at_direction(self, direction) -> np.ndarray:
        """Euler angles so forward (-Z) aligns with direction."""
        d = np.asarray(direction, dtype=float)
        d /= (np.linalg.norm(d) + 1e-12)
        r, _ = Rot.align_vectors([d], [[0, 0, -1]])
        return r.as_euler("xyz", degrees=True)

    # ═══════════════════════════════════════════════════
    # MuJoCo state access
    # ═══════════════════════════════════════════════════

    @property
    def _embodiment(self):
        return self._sim._agents[self._agent_id_local]._embodiment

    def _get_pos_mj_mm(self) -> np.ndarray:
        return np.array(self._embodiment.position, dtype=float) * MM_PER_M

    def _get_euler_deg(self) -> np.ndarray:
        w, x, y, z = self._embodiment.rotation
        return self._normalize_euler(self._quat_wxyz_to_euler(w, x, y, z))

    def _set_pose_mj_mm(self, pos_mj_mm: np.ndarray, euler_deg: np.ndarray):
        pos_m = tuple(pos_mj_mm / MM_PER_M)
        rot = Rot.from_euler("xyz", euler_deg, degrees=True)
        q = rot.as_quat()
        quat_wxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        action = SetAgentPose(
            agent_id=self._agent_id_local,
            location=pos_m, rotation_quat=quat_wxyz,
        )
        self._sim.step([action])

    def _apply_rotation_delta(self, axis: str, degrees: float):
        pos_m = np.array(self._embodiment.position, dtype=float)
        w, x, y, z = self._embodiment.rotation
        current = Rot.from_quat([x, y, z, w])
        delta = Rot.from_euler(axis, degrees, degrees=True)
        new_rot = current * delta
        q = new_rot.as_quat()
        quat_wxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        action = SetAgentPose(
            agent_id=self._agent_id_local,
            location=tuple(pos_m), rotation_quat=quat_wxyz,
        )
        self._sim.step([action])

    # ═══════════════════════════════════════════════════
    # Rendering
    # ═══════════════════════════════════════════════════

    def _render_and_extract(self) -> dict:
        """Render and extract features. All in MuJoCo frame."""
        mj_forward(self._sim.model, self._sim.data)

        obs = self._sim.observations
        state = self._sim.states
        ctx = TransformContext(rng=np.random.RandomState(), state=state)
        obs = self._missing_to_max(obs, ctx)
        obs = self._depth_to_3d(obs, ctx)

        sensor_obs = obs[self._agent_id_local][self._sensor_id_local]
        depth_map = sensor_obs["depth"]
        semantic_3d = sensor_obs.get("semantic_3d")
        cam_to_world = sensor_obs.get("cam_to_world")

        cy, cx = self._sensor_h // 2, self._sensor_w // 2
        center_depth_raw = float(depth_map[cy, cx])

        if center_depth_raw >= 1.0:
            depth_mm = NO_SURFACE_DEPTH_MM
        else:
            depth_mm = center_depth_raw * MM_PER_M

        on_object = depth_mm < ON_OBJECT_DEPTH_MM

        point_normal = None
        k1_mm, k2_mm = 0.0, 0.0

        if semantic_3d is not None and cam_to_world is not None:
            center_id = cy * self._sensor_w + cx
            if center_id < len(semantic_3d) and semantic_3d[center_id, 3] > 0:
                view_dir = cam_to_world[:3, 2]
                try:
                    normal, valid_sn = surface_normal_total_least_squares(
                        semantic_3d, center_id, view_dir
                    )
                    if valid_sn:
                        point_normal = normal.tolist()
                        try:
                            k1, k2, _, _, valid_pc = principal_curvatures(
                                semantic_3d, center_id, normal
                            )
                            if valid_pc:
                                k1_mm = float(k1) / MM_PER_M
                                k2_mm = float(k2) / MM_PER_M
                                if abs(k1_mm) < abs(k2_mm):
                                    k1_mm, k2_mm = k2_mm, k1_mm
                        except Exception:
                            pass
                except Exception:
                    pass

        if not self._owns_sim:
            pos = self._get_pos_mj_mm()
            euler = self._get_euler_deg()
            rot_check = Rot.from_euler("xyz", euler, degrees=True)
            fwd = rot_check.apply([0, 0, -1])
            ray_depth = self._mj_ray_cast(pos, fwd)
            if ray_depth > 0:
                depth_mm = ray_depth
                on_object = ray_depth < ON_OBJECT_DEPTH_MM
                if point_normal is None and on_object:
                    point_normal = (-fwd).tolist()

        return {
            "depth_mm": depth_mm, "point_normal": point_normal,
            "k1_mm": k1_mm, "k2_mm": k2_mm, "on_object": on_object,
        }

    # ═══════════════════════════════════════════════════
    # same_side
    # ═══════════════════════════════════════════════════

    def _compute_same_side(self, agent_normal):
        if self._goal_normal_mj is None:
            return True

        agent_pos = self._get_pos_mj_mm()
        goal_pos = self._current_goal[:3]
        center = self._mj_center_mm
        h = self.height_axis

        a_from_c = (agent_pos - center).copy()
        g_from_c = (goal_pos - center).copy()
        a_from_c[h] = 0
        g_from_c[h] = 0

        a_len = np.linalg.norm(a_from_c)
        g_len = np.linalg.norm(g_from_c)

        if a_len < 1e-8 or g_len < 1e-8:
            return True

        horiz_dot = np.dot(a_from_c / a_len, g_from_c / g_len)
        if horiz_dot < -0.3:
            return False

        gn = np.array(self._goal_normal_mj, dtype=float)
        gn[h] = 0
        gn_len = np.linalg.norm(gn)

        if gn_len < 0.3:
            return True

        goal_outward = np.dot(gn / gn_len, g_from_c / g_len) > 0

        ray_from_center = self._mj_ray_cast(center, a_from_c / a_len)
        agent_outward = (
            ray_from_center > 0 and ray_from_center < a_len - 2.0
        )

        return agent_outward == goal_outward

    def _compute_same_side_old(self, agent_normal):
        if self._goal_normal_mj is None:
            return True
        agent_pos = self._get_pos_mj_mm()
        goal_pos = self._current_goal[:3]
        agent_outward = not self._is_point_inside_mj(agent_pos)
        goal_outward = not self._is_point_inside_mj(goal_pos)
        return agent_outward == goal_outward

    def _is_point_inside_mj(self, pos_mj_mm):
        """Position-based inside/outside test via horizontal ray cast."""
        center = self._mj_center_mm
        h = self.height_axis

        point_height = pos_mj_mm[h]
        rim_height = self.open_edge_height
        if (point_height - rim_height) * self.up_sign > 0:
            return False

        if (self._bottom_height_mj - point_height) * self.up_sign > 5.0:
            return False

        from_center = pos_mj_mm - center
        from_center_horiz = from_center.copy()
        from_center_horiz[h] = 0.0
        horiz_dist = float(np.linalg.norm(from_center_horiz))

        if horiz_dist < 1e-8:
            return True

        direction = -from_center_horiz / horiz_dist
        hit = self._mj_ray_cast(pos_mj_mm, direction)

        if hit > 0 and hit < horiz_dist + 5.0:
            return False
        return True

    # ═══════════════════════════════════════════════════
    # path_blocked
    # ═══════════════════════════════════════════════════

    def _check_path_blocked(self, goal_pos_mj_mm: np.ndarray) -> bool:
        """Check if direct path to goal is blocked."""
        agent_pos = self._get_pos_mj_mm()
        goal_pos = goal_pos_mj_mm[:3]

        direction_raw = goal_pos - agent_pos
        dist_raw = float(np.linalg.norm(direction_raw))
        if dist_raw < 1e-8:
            return False

        euler = self._get_euler_deg()
        rot = Rot.from_euler("xyz", euler, degrees=True)
        agent_normal = -rot.apply([0, 0, -1])
        an_len = float(np.linalg.norm(agent_normal))
        if an_len > 1e-8:
            agent_normal = agent_normal / an_len
        else:
            agent_normal = np.array([0.0, 1.0, 0.0])

        if self._goal_normal_mj is not None:
            goal_normal = np.array(self._goal_normal_mj, dtype=float)
            gn_len = float(np.linalg.norm(goal_normal))
            if gn_len > 1e-8:
                goal_normal = goal_normal / gn_len
                normal_dot = float(np.dot(agent_normal, goal_normal))
                if normal_dot > 0.5:
                    return False

        lift = 6.0
        origin = agent_pos + agent_normal * lift

        if self._goal_normal_mj is not None:
            goal_normal = np.array(self._goal_normal_mj, dtype=float)
            gn_len = float(np.linalg.norm(goal_normal))
            if gn_len > 1e-8:
                goal_normal = goal_normal / gn_len
            else:
                goal_normal = agent_normal
        else:
            goal_normal = agent_normal

        target = goal_pos + goal_normal * lift

        direction = target - origin
        dist = float(np.linalg.norm(direction))
        if dist < 1e-8:
            return False

        hit_dist = self._mj_ray_cast(origin, direction)
        if hit_dist < 0:
            return False
        return hit_dist < (dist - 2.0)

    def _check_path_blocked_old(self, goal_pos_mj_mm: np.ndarray) -> bool:
        agent_pos = self._get_pos_mj_mm()
        direction = goal_pos_mj_mm - agent_pos
        dist_to_goal = float(np.linalg.norm(direction))
        if dist_to_goal < 1e-8:
            return False
        hit_dist = self._mj_ray_cast(agent_pos, direction)
        if hit_dist < 0:
            return False
        return hit_dist < (dist_to_goal - 2.0)

    # ═══════════════════════════════════════════════════
    # Surface point generation
    # ═══════════════════════════════════════════════════

    def _get_goal_normal_runtime(self, goal_pos_mm):
        center = self._mj_center_mm
        to_center = center - goal_pos_mm
        to_center_len = float(np.linalg.norm(to_center))
        if to_center_len < 1e-8:
            return [0.0, 1.0, 0.0]
        to_center_dir = to_center / to_center_len
        hit = self._mj_ray_cast(goal_pos_mm, to_center_dir)
        if hit > 0:
            return (-to_center_dir).tolist()
        return [0.0, 1.0, 0.0]

    def get_random_surface_point(self, **kwargs) -> np.ndarray:
        """Generate random surface point. Returns 6D pose in MuJoCo mm."""
        if not self._has_cad:
            raise RuntimeError(
                "get_random_surface_point requires CAD mesh."
            )
        if "reference_pos" in kwargs and kwargs["reference_pos"] is not None:
            ref_mj_mm = np.array(kwargs["reference_pos"], dtype=float)
            kwargs["reference_pos"] = self._pos_mj_mm_to_cad_mm(ref_mj_mm)

        temp = object.__new__(LightweightEnv)
        temp.mesh = self._cad_mesh
        up_cad = self._dir_mj_to_cad(self.up_direction)
        temp.up_direction = up_cad
        temp.height_axis = int(np.argmax(np.abs(up_cad)))
        temp.up_sign = float(np.sign(up_cad[temp.height_axis]))
        temp.open_edge_height = (
            self._cad_mesh.bounds[1][temp.height_axis]
            if temp.up_sign > 0
            else self._cad_mesh.bounds[0][temp.height_axis]
        )

        def cad_look_at(direction):
            d = np.asarray(direction, dtype=float)
            d /= (np.linalg.norm(d) + 1e-12)
            r, _ = Rot.align_vectors([d], [[0, 0, -1]])
            return r.as_euler("xyz", degrees=True)

        temp._look_at_direction = cad_look_at

        cad_pose = temp.get_random_surface_point(**kwargs)

        pos_mj_mm = self._pos_cad_to_mj_mm(cad_pose[:3])

        cad_rot = Rot.from_euler("xyz", cad_pose[3:], degrees=True)
        forward_cad = cad_rot.apply([0, 0, -1])
        forward_mj = self._dir_cad_to_mj(forward_cad)
        euler_mj = self._look_at_direction(forward_mj)

        return np.concatenate([pos_mj_mm, euler_mj])

    def set_goal(self, goal_pose):
        """Set goal in MuJoCo mm."""
        self._current_goal = np.array(goal_pose, dtype=float)
        if self._has_cad:
            if self._mj_mesh is not None:
                # MJ mesh mode — goal normal directly from MJ mesh
                self._goal_normal_mj = self._get_goal_normal_from_mesh(
                    goal_pose[:3]
                )
            else:
                # CAD mesh mode — convert and get normal
                goal_pos_cad_mm = self._pos_mj_mm_to_cad_mm(goal_pose[:3])
                self._goal_normal_mj = self._get_goal_normal_mj(goal_pos_cad_mm)
        else:
            self._goal_normal_mj = self._get_goal_normal_runtime(
                goal_pose[:3]
            )

    def _get_goal_normal_from_mesh(self, goal_pos_mj_mm: np.ndarray) -> List[float]:
        """Get goal normal from MJ mesh (already in MJ frame)."""
        _, _, face_id = self._mj_mesh.nearest.on_surface([goal_pos_mj_mm])
        normal = self._mj_mesh.face_normals[face_id[0]].copy()
        normal /= (np.linalg.norm(normal) + 1e-12)
        return normal.tolist()
        
    def _get_goal_normal_mj(
        self, goal_pos_cad_mm: np.ndarray
    ) -> List[float]:
        """Get goal normal from CAD, convert to MuJoCo frame."""
        if not self._has_cad:
            raise RuntimeError("_get_goal_normal_mj requires CAD mesh")
        _, _, face_id = self._cad_mesh.nearest.on_surface(
            [goal_pos_cad_mm]
        )
        normal_cad = self._cad_mesh.face_normals[face_id[0]]
        normal_mj = self._dir_cad_to_mj(normal_cad)
        normal_mj /= (np.linalg.norm(normal_mj) + 1e-12)
        return normal_mj.tolist()

    # ═══════════════════════════════════════════════════
    # Core interface
    # ═══════════════════════════════════════════════════

    def reset(self, position=None, rotation=None):
        self._passed_through = False
        self._detach_had_collision = False
        self._edge_traversed = False
        self._current_goal = None
        self._current_goal_cad = None
        self._goal_normal_mj = None
        self._prev_normal = None
        self._last_detach_sub_steps = 1

        if position is not None:
            if self._has_cad:
                pos_mj_mm = self._pos_cad_to_mj_mm(
                    np.array(position, dtype=float)
                )
                if rotation is not None:
                    cad_rot = Rot.from_euler("xyz", rotation, degrees=True)
                    fwd_cad = cad_rot.apply([0, 0, -1])
                    fwd_mj = self._dir_cad_to_mj(fwd_cad)
                    euler = self._look_at_direction(fwd_mj)
                else:
                    euler = np.zeros(3)
            else:
                pos_mj_mm = np.array(position, dtype=float)
                if rotation is not None:
                    euler = np.array(rotation, dtype=float)
                else:
                    euler = np.zeros(3)
        else:
            if self._has_cad:
                points, face_ids = self._cad_mesh.sample(
                    1, return_index=True,
                )
                normal_cad = self._cad_mesh.face_normals[face_ids[0]]
                pos_cad_mm = points[0] + normal_cad * 2.0
                pos_mj_mm = self._pos_cad_to_mj_mm(pos_cad_mm)
                normal_mj = self._dir_cad_to_mj(-normal_cad)
                euler = self._look_at_direction(normal_mj)

                if rotation is not None:
                    cad_rot = Rot.from_euler("xyz", rotation, degrees=True)
                    fwd_cad = cad_rot.apply([0, 0, -1])
                    fwd_mj = self._dir_cad_to_mj(fwd_cad)
                    euler = self._look_at_direction(fwd_mj)
            else:
                raise RuntimeError(
                    "Random reset requires CAD mesh."
                )

        euler = self._normalize_euler(euler)
        self._set_pose_mj_mm(pos_mj_mm, euler)
        return self.get_sensor_data()

    def get_pose(self) -> np.ndarray:
        return np.concatenate([self._get_pos_mj_mm(), self._get_euler_deg()])

    def get_sensor_data(self) -> dict:
        rendered = self._render_and_extract()

        goal_normal = self._goal_normal_mj
        path_blocked = False
        same_side = True
        if self._current_goal is not None:
            snapper = self._ensure_snapper() if self._has_cad else None
            if snapper is not None:
                agent_pos = self._get_pos_mj_mm()
                same_side = snapper.is_reachable_by_surface(
                    agent_pos, self._current_goal[:3]
                )

        if self._current_goal is not None:
            goal_pos = self._current_goal[:3]
            path_blocked = self._check_path_blocked(goal_pos)

        return {
            "point_normal": rendered["point_normal"],
            "k1": rendered["k1_mm"],
            "k2": rendered["k2_mm"],
            "principal_curvatures": [rendered["k1_mm"], rendered["k2_mm"]],
            "on_object": rendered["on_object"],
            "depth": rendered["depth_mm"],
            "passed_through": self._passed_through,
            "goal_normal": goal_normal,
            "detach_had_collision": self._detach_had_collision,
            "detach_sub_steps": self._last_detach_sub_steps,
            "path_blocked": path_blocked,
            "up_direction": self.up_direction.tolist(),
            "object_center": self._mj_center_mm.tolist(),
            "same_side": same_side,
            "object_extents": self._mj_extents_mm.tolist(),
            "edge_traversed": self._edge_traversed,
            "open_edge_height": self.open_edge_height,
            "snap_debug": self._last_snap_debug,
            "wall_side_debug": getattr(self, "_wall_side_debug", ""),
        }

    # ═══════════════════════════════════════════════════
    # Actions
    # ═══════════════════════════════════════════════════

    def step(self, action_index, action_space):
        self._detach_had_collision = False
        self._edge_traversed = False
        self._passed_through = False

        pre = self._render_and_extract()
        self._prev_normal = pre["point_normal"]

        info = action_space.get_info(action_index)
        name = info.name

        if name == "move_tangentially":
            self._do_move_tangentially(
                info.direction_degrees, action_space.surface_step
            )
        elif name == "free_forward":
            self._do_move_forward(action_space.free_step)
        elif name == "free_backward":
            self._do_move_forward(-action_space.free_step_backward)
        elif name == "free_forward_small":
            self._do_move_forward(action_space.free_step_small)
        elif name == "look_up":
            self._apply_rotation_delta("x", action_space.rotation_step)
        elif name == "look_down":
            self._apply_rotation_delta("x", -action_space.rotation_step)
        elif name == "look_up_big":
            self._apply_rotation_delta("x", action_space.rotation_step_big)
        elif name == "look_down_big":
            self._apply_rotation_delta(
                "x", -action_space.rotation_step_big
            )
        elif name == "turn_left":
            self._apply_rotation_delta("y", action_space.rotation_step)
        elif name == "turn_right":
            self._apply_rotation_delta("y", -action_space.rotation_step)
        elif name == "turn_left_big":
            self._apply_rotation_delta("y", action_space.rotation_step_big)
        elif name == "turn_right_big":
            self._apply_rotation_delta(
                "y", -action_space.rotation_step_big
            )
        elif name == "rotate_sensor_+":
            self._apply_rotation_delta("z", action_space.rotation_step)
        elif name == "rotate_sensor_-":
            self._apply_rotation_delta("z", -action_space.rotation_step)
        elif name == "orient_horizontal":
            self._do_orient_horizontal(
                info.rotation_degrees, info.forward_distance,
                info.left_distance,
            )
        elif name == "orient_vertical":
            self._do_orient_vertical(
                info.rotation_degrees, info.forward_distance,
                info.down_distance,
            )
        elif name == "detach":
            if self._current_goal is not None:
                self._do_detach(
                    self._current_goal, action_space.free_step * 3
                )

        # Edge detection (post-hoc normal comparison)
        post = self._render_and_extract()
        if (
            self._prev_normal is not None
            and post["point_normal"] is not None
        ):
            dot = float(
                np.dot(
                    np.array(self._prev_normal),
                    np.array(post["point_normal"]),
                )
            )
            if dot < 0.707:
                self._edge_traversed = True

        return self.get_sensor_data()

    # ═══════════════════════════════════════════════════
    # Tangential move (NEW: delegated to MeshSurfaceSnapper)
    # ═══════════════════════════════════════════════════

    def _ensure_snapper(self):
        """Lazy-init snapper on MJ mesh (preferred) or CAD mesh."""
        if self._snapper is not None:
            return self._snapper

        from hybrid_rl.envs.surface.mesh_surface_snapper import (
            MeshSurfaceSnapper,
        )

        if self._mj_mesh is not None:
            mesh = self._mj_mesh
        elif self._cad_mesh is not None:
            mesh = self._cad_mesh
        else:
            return None

        self._snapper = MeshSurfaceSnapper(
            mesh=mesh,
            up_direction=self.up_direction,
            height_axis=self.height_axis,
            up_sign=self.up_sign,
            open_edge_height=self.open_edge_height,
            is_hollow=self._check_is_hollow_cad(),
        )
        return self._snapper

    def _check_is_hollow_cad(self) -> bool:
        """Check if CAD mesh is hollow. Uses same logic as LightweightEnv."""
        # If mesh_name available from object name, use it
        # Otherwise default to False (safe)
        # return False  # TODO: pass mesh_name or is_hollow from config
        HOLLOW_MESHES = {"mug", "vase", "cup", "bowl"}
        if self._mesh_name is not None:
            # Check if any hollow keyword is in the name
            name_lower = self._mesh_name.lower()
            return any(h in name_lower for h in HOLLOW_MESHES)
        return False

    def _extract_mj_mesh(self, geom_name: str):
        """Extract trimesh from MuJoCo geom in world frame (mm).
        
        Returns trimesh.Trimesh or None if geom is not a mesh.
        """
        model = self._sim.model
        data = self._sim.data

        geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
        )
        if geom_id < 0 or model.geom_type[geom_id] != 7:
            return None

        mesh_id = model.geom_dataid[geom_id]
        if mesh_id < 0:
            return None

        vert_start = model.mesh_vertadr[mesh_id]
        vert_count = model.mesh_vertnum[mesh_id]
        verts = model.mesh_vert[vert_start:vert_start + vert_count].copy()

        face_start = model.mesh_faceadr[mesh_id]
        face_count = model.mesh_facenum[mesh_id]
        faces = model.mesh_face[face_start:face_start + face_count].copy()

        geom_pos = data.geom_xpos[geom_id]
        geom_mat = data.geom_xmat[geom_id].reshape(3, 3)
        verts_world = (geom_mat @ verts.T).T + geom_pos
        verts_world_mm = verts_world * MM_PER_M

        mesh = trimesh.Trimesh(
            vertices=verts_world_mm, faces=faces, process=False
        )

        logger.info(
            "Extracted MJ mesh '%s': %d verts, %d faces, "
            "bounds_mm=%s .. %s",
            geom_name, vert_count, face_count,
            verts_world_mm.min(axis=0).round(1).tolist(),
            verts_world_mm.max(axis=0).round(1).tolist(),
        )
        return mesh

    def _do_move_tangentially(self, direction_degrees, step_mm):
        """Tangential move via snapper (MJ mesh) + MJ snap.
        
        1. Snapper navigates on extracted MJ mesh (edge traversal, hollow)
        2. MJ _snap_to_surface finalizes position + orientation
        3. If MJ snap fails — rollback + MJ fallback
        """
        snapper = self._ensure_snapper() if self._has_cad else None

        if snapper is None:
            self._do_move_tangentially_mj_fallback(
                direction_degrees, step_mm
            )
            return

        old_pos_mj = self._get_pos_mj_mm().copy()
        old_euler_mj = self._get_euler_deg().copy()

        # ═══ Snapper in MJ frame — NO coordinate conversion ═══
        pose = np.concatenate([old_pos_mj, old_euler_mj])

        goal_pos = None
        if self._current_goal is not None:
            goal_pos = self._current_goal[:3]

        res = snapper.move_tangentially(
            pose=pose,
            direction_degrees=direction_degrees,
            step_size=float(step_mm),
            snap_to_surface=True,
            goal_pos=goal_pos,
        )

        new_pose = res["pose"]
        edge_traversed = bool(res.get("edge_traversed", False))
        snap_core = str(res.get("snap_debug", ""))

        # ═══ Place agent at snapper position ═══
        self._set_pose_mj_mm(
            new_pose[:3], self._normalize_euler(new_pose[3:6])
        )

        # ═══ Post: MJ snap for physical precision ═══
        # Snapper uses trimesh face_normals, MuJoCo uses interpolated
        # vertex normals. On curved surfaces (mug, cylinder) the
        # difference can be large enough that agent "looks" away
        # from MJ surface → depth=100. Full MJ snap fixes this.
        snapper_rot = Rot.from_euler(
            "xyz", new_pose[3:6], degrees=True
        )
        snapper_normal = -snapper_rot.apply([0, 0, -1])
        snapper_normal /= (np.linalg.norm(snapper_normal) + 1e-12)

        snap_ok = self._snap_to_surface(
            prev_normal=snapper_normal.tolist()
        )

        # Verify snap quality — must be on surface
        if snap_ok:
            post_check = self._render_and_extract()
            if post_check["depth_mm"] > ON_OBJECT_DEPTH_MM:
                snap_ok = False  # snap found wrong surface

        if not snap_ok:
            # MJ snap failed or found wrong surface.
            # Rollback and use MJ-only fallback.
            self._set_pose_mj_mm(old_pos_mj, old_euler_mj)
            self._do_move_tangentially_mj_fallback(
                direction_degrees, step_mm
            )
            self._edge_traversed = edge_traversed
            self._last_snap_debug = (
                f"{snap_core}|src=snapper->mj_fallback"
                f"|dir={direction_degrees:.0f}|step={step_mm:.1f}"
            )
            self._wall_side_debug = str(
                res.get("wall_side_debug", "")
            )
            return
        
        # ═══ Propagate ═══
        self._edge_traversed = edge_traversed

        final_pos_mj = self._get_pos_mj_mm()
        moved = float(np.linalg.norm(final_pos_mj - old_pos_mj))

        self._last_snap_debug = (
            f"{snap_core}|src=mj_mesh"
            f"|mj_snap={int(snap_ok)}"
            f"|d_mj={moved:.1f}"
            f"|dir={direction_degrees:.0f}|step={step_mm:.1f}"
        )
        self._wall_side_debug = str(res.get("wall_side_debug", ""))

    def _do_move_tangentially_mj_fallback(
        self, direction_degrees, step_mm
    ):
        """Simple MJ-based tangential move without CAD snapper.

        Used when no CAD mesh is available. Moves along tangent
        plane estimated from MuJoCo normal, then snaps via MJ ray cast.
        """
        self._last_snap_debug = ""
        pos = self._get_pos_mj_mm()
        euler = self._get_euler_deg()
        rot = Rot.from_euler("xyz", euler, degrees=True)

        rendered = self._render_and_extract()
        normal = rendered["point_normal"]

        if normal is None:
            angle_rad = np.radians(direction_degrees)
            local_dir = np.array(
                [np.sin(angle_rad), 0.0, -np.cos(angle_rad)]
            )
            local_dir /= (np.linalg.norm(local_dir) + 1e-12)
            world_dir = rot.apply(local_dir)
            new_pos = pos + world_dir * step_mm
            self._set_pose_mj_mm(new_pos, euler)
            return

        n = np.array(normal, dtype=float)
        n /= (np.linalg.norm(n) + 1e-12)

        # Build tangent basis
        right_world = rot.apply([1.0, 0.0, 0.0])
        t1 = right_world - np.dot(right_world, n) * n
        t1_norm = np.linalg.norm(t1)
        if t1_norm < 1e-8:
            up_world = rot.apply([0.0, 1.0, 0.0])
            t1 = up_world - np.dot(up_world, n) * n
            t1_norm = np.linalg.norm(t1)
        if t1_norm < 1e-8:
            tmp = np.array([0.0, 1.0, 0.0])
            if abs(np.dot(tmp, n)) > 0.9:
                tmp = np.array([0.0, 0.0, 1.0])
            t1 = np.cross(n, tmp)
            t1_norm = np.linalg.norm(t1)
        t1 /= (t1_norm + 1e-12)
        t2 = np.cross(n, t1)
        t2 /= (np.linalg.norm(t2) + 1e-12)

        a = np.radians(direction_degrees)
        world_dir = np.cos(a) * t1 + np.sin(a) * t2
        world_dir /= (np.linalg.norm(world_dir) + 1e-12)

        old_pos = pos.copy()
        old_euler = euler.copy()

        new_pos = pos + world_dir * step_mm
        self._set_pose_mj_mm(new_pos, euler)

        snap_ok = self._snap_to_surface(prev_normal=normal)

        if snap_ok:
            post_snap = self._render_and_extract()
            if not post_snap["on_object"] and post_snap["depth_mm"] < 15.0:
                self._snap_to_surface(
                    prev_normal=post_snap.get("point_normal")
                )
            return

        # Half-step fallback
        half_pos = old_pos + world_dir * step_mm * 0.5
        self._set_pose_mj_mm(half_pos, old_euler)
        snap_half = self._snap_to_surface(prev_normal=normal)

        if snap_half:
            half_rendered = self._render_and_extract()
            half_normal = half_rendered["point_normal"]
            pos_after_half = self._get_pos_mj_mm()
            euler_after_half = self._get_euler_deg()

            full_pos = pos_after_half + world_dir * step_mm * 0.5
            self._set_pose_mj_mm(full_pos, euler_after_half)
            snap_full = self._snap_to_surface(prev_normal=half_normal)

            if snap_full:
                self._edge_traversed = True
                post_edge = self._render_and_extract()
                if (
                    not post_edge["on_object"]
                    and post_edge["depth_mm"] < 15.0
                ):
                    self._snap_to_surface(
                        prev_normal=post_edge.get("point_normal")
                    )
                return

        self._set_pose_mj_mm(old_pos, old_euler)

    # ═══════════════════════════════════════════════════
    # MJ-native snap (kept for fallback / future robot use)
    # ═══════════════════════════════════════════════════

    def _snap_to_surface(self, prev_normal=None):
        pos = self._get_pos_mj_mm()
        euler = self._get_euler_deg()
        rot = Rot.from_euler("xyz", euler, degrees=True)
        forward = rot.apply([0, 0, -1])
        pos_after_move = pos.copy()

        candidates = []
        candidate_sources = []

        hit = self._mj_ray_cast(pos, forward)
        if 0 < hit < self._snap_max_dist:
            candidates.append((forward.copy(), hit))
            candidate_sources.append("forward")

        if prev_normal is not None:
            prev_n = np.array(prev_normal, dtype=float)
            prev_n /= (np.linalg.norm(prev_n) + 1e-12)
            hit = self._mj_ray_cast(pos, -prev_n)
            if 0 < hit < self._snap_max_dist:
                candidates.append((-prev_n.copy(), hit))
                candidate_sources.append("prev_normal")

        if not candidates:
            hit, probe_dir = self._multi_probe_ray_cast(
                pos, forward, rot,
                max_dist=self._snap_max_dist, surface_step=3.0,
            )
            if 0 < hit < self._snap_max_dist:
                candidates.append((probe_dir.copy(), hit))
                candidate_sources.append("cone_fwd")

        if not candidates and prev_normal is not None:
            prev_n = np.array(prev_normal, dtype=float)
            prev_n /= (np.linalg.norm(prev_n) + 1e-12)
            neg_n = -prev_n
            try:
                align_rot, _ = Rot.align_vectors([neg_n], [[0, 0, -1]])
            except Exception:
                align_rot = rot
            hit, probe_dir = self._multi_probe_ray_cast(
                pos, neg_n, align_rot,
                max_dist=self._snap_max_dist, surface_step=3.0,
            )
            if 0 < hit < self._snap_max_dist:
                candidates.append((probe_dir.copy(), hit))
                candidate_sources.append("cone_pn")

        if not candidates:
            to_center = self._mj_center_mm - pos
            to_center_dist = np.linalg.norm(to_center)
            if to_center_dist > 1e-8:
                to_center_dir = to_center / to_center_dist
                hit = self._mj_ray_cast(pos, to_center_dir)
                if 0 < hit < self._snap_max_dist:
                    candidates.append((to_center_dir.copy(), hit))
                    candidate_sources.append("to_center")

        if not candidates:
            self._last_snap_debug = "snap=FAIL|no_cands"
            return False

        paired = list(zip(candidates, candidate_sources))
        paired.sort(key=lambda c: c[0][1])
        (best_dir, best_dist), best_source = paired[0]

        self._last_snap_debug = (
            f"snap={best_source}|sd={best_dist:.1f}"
            f"|cands={','.join(candidate_sources)}"
        )

        approach = best_dist - SNAP_TARGET_DEPTH_MM
        if abs(approach) > 0.3:
            snap_pos = pos + best_dir * approach
        else:
            snap_pos = pos.copy()

        snap_euler = self._look_at_direction(best_dir)
        self._set_pose_mj_mm(snap_pos, snap_euler)

        rendered = self._render_and_extract()

        if rendered["depth_mm"] >= NO_SURFACE_DEPTH_MM:
            self._last_snap_debug += "|render=NO_SURFACE"
            return False

        new_normal = rendered["point_normal"]

        if new_normal is None:
            self._last_snap_debug += "|render=no_normal"
            return True

        normal_arr = np.array(new_normal, dtype=float)
        n_len = np.linalg.norm(normal_arr)
        if n_len < 1e-8:
            self._last_snap_debug += "|render=zero_normal"
            return True

        normal_arr /= n_len

        if prev_normal is not None:
            prev_n = np.array(prev_normal, dtype=float)
            prev_n /= (np.linalg.norm(prev_n) + 1e-12)
            dot = float(np.dot(normal_arr, prev_n))

            self._last_snap_debug += f"|ndot={dot:.2f}"

            if dot < -0.1:
                prev_hit = self._mj_ray_cast(pos_after_move, -prev_n)
                if 0 < prev_hit < 5.0:
                    approach2 = prev_hit - SNAP_TARGET_DEPTH_MM
                    alt_pos = pos_after_move - prev_n * approach2
                    alt_vec = alt_pos - pos_after_move
                    alt_dist = float(np.linalg.norm(alt_vec))
                    safe = True
                    if alt_dist > 0.5:
                        alt_check_dir = alt_vec / alt_dist
                        alt_hit = self._mj_ray_cast(
                            pos_after_move, alt_check_dir
                        )
                        if 0 < alt_hit < alt_dist - 0.5:
                            safe = False
                    if safe:
                        alt_euler = self._look_at_direction(-prev_n)
                        self._set_pose_mj_mm(alt_pos, alt_euler)
                        check = self._render_and_extract()
                        if check["depth_mm"] < NO_SURFACE_DEPTH_MM:
                            self._last_snap_debug += "|fix=alt_pos"
                            return True

                self._edge_traversed = True
                self._last_snap_debug += "|fix=edge_traversed"

            elif dot < 0:
                normal_arr = -normal_arr
                self._last_snap_debug += "|fix=flip_normal"

        final_euler = self._look_at_direction(-normal_arr)
        self._set_pose_mj_mm(snap_pos, final_euler)

        final_check = self._render_and_extract()
        if final_check["depth_mm"] >= NO_SURFACE_DEPTH_MM:
            self._set_pose_mj_mm(snap_pos, snap_euler)
            self._last_snap_debug += "|fix=fallback_orient"

        fc_normal = (
            final_check.get("point_normal")
            if final_check["depth_mm"] < NO_SURFACE_DEPTH_MM
            else None
        )
        if fc_normal is None:
            fc_normal = rendered.get("point_normal")
        if fc_normal is not None:
            self._last_snap_debug += (
                f"|fn=[{fc_normal[0]:.2f},"
                f"{fc_normal[1]:.2f},{fc_normal[2]:.2f}]"
            )

        return True

    def _estimate_extents_runtime(self):
        center = self._mj_center_mm
        half_extents = np.zeros(3)
        far_dist = 500.0

        for axis in range(3):
            for sign in [1.0, -1.0]:
                direction = np.zeros(3)
                direction[axis] = -sign
                origin = center.copy()
                origin[axis] += sign * far_dist
                hit = self._mj_ray_cast(origin, direction)
                if 0 < hit < far_dist:
                    half_extents[axis] = max(
                        half_extents[axis], far_dist - hit
                    )

        for axis in range(3):
            other_axes = [i for i in range(3) if i != axis]
            for offset in [-20.0, 0.0, 20.0]:
                for sign in [1.0, -1.0]:
                    direction = np.zeros(3)
                    direction[axis] = -sign
                    origin = center.copy()
                    origin[axis] += sign * far_dist
                    origin[other_axes[0]] += offset
                    hit = self._mj_ray_cast(origin, direction)
                    if 0 < hit < far_dist:
                        half_extents[axis] = max(
                            half_extents[axis], far_dist - hit
                        )

        extents = half_extents * 2.0
        for axis in range(3):
            if extents[axis] < 1.0:
                extents[axis] = 100.0
        return extents

    def _multi_probe_ray_cast(
        self, pos, forward, rot,
        max_dist=10.0, surface_step=3.0,
    ) -> tuple:
        """Cast rays in a cone around forward direction."""
        right = rot.apply([1, 0, 0])
        up = rot.apply([0, 1, 0])

        probe_angles = [15, 30, 45, 60]
        probe_dirs = [
            up, -up, right, -right,
            (up + right) / np.sqrt(2),
            (up - right) / np.sqrt(2),
            (-up + right) / np.sqrt(2),
            (-up - right) / np.sqrt(2),
        ]

        best_dist = max_dist
        best_direction = None

        for angle_deg in probe_angles:
            angle_rad = np.radians(angle_deg)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            for probe_dir in probe_dirs:
                probed = forward * cos_a + probe_dir * sin_a
                probed /= (np.linalg.norm(probed) + 1e-12)
                hit = self._mj_ray_cast(pos, probed)
                if 0 < hit < best_dist:
                    best_dist = hit
                    best_direction = probed

        if best_direction is not None:
            return best_dist, best_direction
        return -1.0, forward

    def pose_mj_to_cad(self, pose_mj: np.ndarray) -> np.ndarray:
        """Convert 6D pose from MuJoCo frame to CAD frame."""
        if not self._has_cad:
            return pose_mj.copy()

        pos_cad = self._pos_mj_mm_to_cad_mm(pose_mj[:3])
        mj_rot = Rot.from_euler("xyz", pose_mj[3:], degrees=True)
        fwd_mj = mj_rot.apply([0, 0, -1])
        fwd_cad = self._dir_mj_to_cad(fwd_mj)
        d = fwd_cad / (np.linalg.norm(fwd_cad) + 1e-12)
        r, _ = Rot.align_vectors([d], [[0, 0, -1]])
        euler_cad = r.as_euler("xyz", degrees=True)
        return np.concatenate([pos_cad, euler_cad])

    # ═══════════════════════════════════════════════════
    # Other actions (unchanged)
    # ═══════════════════════════════════════════════════

    def _do_move_forward(self, step_mm: float):
        old_pos = self._get_pos_mj_mm().copy()
        w, x, y, z = self._embodiment.rotation
        rot = Rot.from_quat([x, y, z, w])
        forward = rot.apply([0, 0, -1])

        distance_m = step_mm / MM_PER_M
        action = MoveForward(
            agent_id=self._agent_id_local, distance=distance_m
        )
        self._sim.step([action])

        self._passed_through = False
        if abs(step_mm) > 0.5:
            move_dir = forward * np.sign(step_mm)
            hit_dist = self._mj_ray_cast(old_pos, move_dir)
            if hit_dist > 0 and hit_dist < abs(step_mm):
                self._passed_through = True

    def _do_orient_horizontal(self, rotation_deg, forward_mm, left_mm):
        action = OrientHorizontal(
            agent_id=self._agent_id_local,
            rotation_degrees=-rotation_deg,
            left_distance=left_mm / MM_PER_M,
            forward_distance=forward_mm / MM_PER_M,
        )
        self._sim.step([action])

    def _do_orient_vertical(self, rotation_deg, forward_mm, down_mm):
        action = OrientVertical(
            agent_id=self._agent_id_local,
            rotation_degrees=rotation_deg,
            down_distance=down_mm / MM_PER_M,
            forward_distance=forward_mm / MM_PER_M,
        )
        self._sim.step([action])

    def _do_detach(self, goal_pose, detach_distance_mm):
        self._detach_had_collision = False
        self._last_detach_sub_steps = 1

        rendered = self._render_and_extract()
        normal = rendered["point_normal"]
        if normal is None:
            return

        normal_arr = np.array(normal, dtype=float)
        normal_arr /= (np.linalg.norm(normal_arr) + 1e-12)

        up = np.array(self.up_direction, dtype=float)
        if np.dot(normal_arr, up) < -0.7:
            normal_arr = up.copy()

        old_pos = self._get_pos_mj_mm().copy()

        hit_dist = self._mj_ray_cast(old_pos, normal_arr)
        if hit_dist > 0 and hit_dist < detach_distance_mm:
            self._detach_had_collision = True
            return

        new_pos = old_pos + normal_arr * detach_distance_mm

        goal_pos = goal_pose[:3]
        goal_dir = goal_pos - new_pos
        goal_dist = np.linalg.norm(goal_dir)

        if goal_dist > 1e-8:
            goal_dir /= goal_dist
            dot = float(np.dot(goal_dir, normal_arr))

            if dot < -0.2:
                tangent = goal_dir - dot * normal_arr
                t_len = float(np.linalg.norm(tangent))
                if t_len > 1e-8:
                    tangent /= t_len
                    fly_dir = normal_arr * 0.7 + tangent * 0.7
                else:
                    fly_dir = normal_arr
                fly_dir /= (np.linalg.norm(fly_dir) + 1e-12)
            else:
                fly_dir = goal_dir + normal_arr * 0.3
                fly_dir /= (np.linalg.norm(fly_dir) + 1e-12)

            new_euler = self._look_at_direction(fly_dir)
        else:
            new_euler = self._get_euler_deg()

        self._set_pose_mj_mm(new_pos, self._normalize_euler(new_euler))

    # ═══════════════════════════════════════════════════
    # RLEnvironment protocol
    # ═══════════════════════════════════════════════════

    def step_discrete(self, action_idx: int, action_space) -> dict:
        return self.step(action_idx, action_space)

    def step_continuous(
        self, action_type: int, action_params: np.ndarray
    ) -> dict:
        self._detach_had_collision = False
        self._edge_traversed = False
        self._passed_through = False

        pre = self._render_and_extract()
        self._prev_normal = pre["point_normal"]

        if action_type == 0:
            sin_a = float(action_params[0])
            cos_a = float(action_params[1])
            angle_deg = float(np.degrees(np.arctan2(sin_a, cos_a)))
            distance = float(np.clip(action_params[2], 0.5, 15.0))
            self._do_move_tangentially(angle_deg, distance)

        elif action_type == 1:
            distance = float(np.clip(action_params[0], -25.0, 25.0))
            self._do_move_forward(distance)

        elif action_type == 2:
            sin_a = float(action_params[0])
            cos_a = float(action_params[1])
            rotation = float(np.degrees(np.arctan2(sin_a, cos_a)))
            rotation = float(np.clip(rotation, -45.0, 45.0))
            self._apply_rotation_delta("y", rotation)

        elif action_type == 3:
            sin_a = float(action_params[0])
            cos_a = float(action_params[1])
            rotation = float(np.degrees(np.arctan2(sin_a, cos_a)))
            rotation = float(np.clip(rotation, -45.0, 45.0))
            self._apply_rotation_delta("x", rotation)

        elif action_type == 4:
            sin_a = float(action_params[0])
            cos_a = float(action_params[1])
            rotation = float(np.degrees(np.arctan2(sin_a, cos_a)))
            rotation = float(np.clip(rotation, -45.0, 45.0))
            self._apply_rotation_delta("z", rotation)

        elif action_type == 5:
            rotation = float(action_params[0])
            left_dist = float(action_params[1])
            fwd_dist = float(action_params[2])
            self._do_orient_horizontal(rotation, fwd_dist, left_dist)

        elif action_type == 6:
            rotation = float(action_params[0])
            down_dist = float(action_params[1])
            fwd_dist = float(action_params[2])
            self._do_orient_vertical(rotation, fwd_dist, down_dist)

        elif action_type == 7:
            if self._current_goal is not None:
                self._do_detach(self._current_goal, 24.0)

        post = self._render_and_extract()
        if (
            self._prev_normal is not None
            and post["point_normal"] is not None
        ):
            dot = float(
                np.dot(
                    np.array(self._prev_normal),
                    np.array(post["point_normal"]),
                )
            )
            if dot < 0.707:
                self._edge_traversed = True

        return self.get_sensor_data()

    @property
    def supports_continuous(self) -> bool:
        return True

    @property
    def supports_offline_retrain(self) -> bool:
        return False

    # ═══════════════════════════════════════════════════
    # Debug / Rendering (unchanged)
    # ═══════════════════════════════════════════════════

    def render_episode_frame(
        self,
        agent_pose: np.ndarray,
        goal_pose: np.ndarray,
        filepath: str,
        trail_poses: list[np.ndarray] | None = None,
        text: str = "",
        step_num: int = 0,
        distance: float = 0.0,
        result: str = "",
    ) -> None:
        """Render split-view frame: MuJoCo solid + wireframe."""
        mj_forward(self._sim.model, self._sim.data)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        fb_w = self._sim.model.vis.global_.offwidth
        fb_h = self._sim.model.vis.global_.offheight
        render_half_w = min(fb_w, 256)
        render_h = min(fb_h, 256)

        target_half_w = 256
        target_h = 256
        target_w = target_half_w * 2

        if self._scene_renderer is None:
            self._scene_renderer = mujoco.Renderer(
                self._sim.model, height=render_h, width=render_half_w
            )

        agent_m = np.array(self._embodiment.position, dtype=float)
        goal_m = goal_pose[:3] / MM_PER_M

        max_ext = float(max(self._mj_extents_mm)) / MM_PER_M
        sphere_size = max_ext * 0.03
        trail_size = sphere_size * 0.25

        midpoint = (agent_m + goal_m) / 2
        cam_dist = max_ext * 1.3
        to_agent = agent_m.copy()
        to_agent[2] = 0
        ta_len = np.linalg.norm(to_agent)
        azimuth = (
            np.degrees(np.arctan2(to_agent[1], to_agent[0]))
            if ta_len > 1e-5 else 135
        )

        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = midpoint
        camera.distance = cam_dist
        camera.azimuth = azimuth + 90
        camera.elevation = -25

        def _build_scene_geoms(scene):
            agent_m_local = agent_pose[:3] / MM_PER_M
            if trail_poses:
                trail = trail_poses[-50:]
                for t_pos in trail:
                    if scene.ngeom >= scene.maxgeom:
                        break
                    t_m = np.array(t_pos[:3], dtype=float) / MM_PER_M
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        [trail_size, 0, 0], t_m,
                        np.eye(3).flatten(),
                        [1.0, 0.65, 0.0, 0.8],
                    )
                    scene.ngeom += 1

            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    [sphere_size, 0, 0], agent_m_local,
                    np.eye(3).flatten(),
                    [0.2, 0.2, 1.0, 1.0],
                )
                scene.ngeom += 1

            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    [sphere_size * 1.0, 0, 0], goal_m,
                    np.eye(3).flatten(),
                    [0.2, 1.0, 0.2, 1.0],
                )
                scene.ngeom += 1

            if scene.ngeom < scene.maxgeom:
                rot = Rot.from_euler("xyz", agent_pose[3:], degrees=True)
                fwd = rot.apply([0, 0, -1])
                gaze_end = agent_m_local + fwd * sphere_size * 2.5
                midpt = (agent_m_local + gaze_end) / 2
                d = gaze_end - agent_m_local
                length = float(np.linalg.norm(d))
                if length > 1e-8:
                    d /= length
                    za = np.array([0, 0, 1.0])
                    v = np.cross(za, d)
                    c = float(np.dot(za, d))
                    if abs(c + 1) < 1e-6:
                        rm = np.diag([-1.0, -1.0, 1.0])
                    elif np.linalg.norm(v) < 1e-8:
                        rm = np.eye(3)
                    else:
                        vx = np.array([
                            [0, -v[2], v[1]],
                            [v[2], 0, -v[0]],
                            [-v[1], v[0], 0],
                        ])
                        rm = np.eye(3) + vx + vx @ vx / (1 + c)
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        [sphere_size * 0.15, length / 2, 0],
                        midpt, rm.flatten(),
                        [1.0, 0.0, 0.0, 1.0],
                    )
                    scene.ngeom += 1

        def _render_view(transparent=False):
            model = self._sim.model
            max_geom = 100
            scene = mujoco.MjvScene(model, maxgeom=max_geom)
            opt = mujoco.MjvOption()
            if transparent:
                opt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = False
                scene_flags_wireframe = True
            else:
                scene_flags_wireframe = False

            mujoco.mjv_updateScene(
                model, self._sim.data, opt, None,
                camera, mujoco.mjtCatBit.mjCAT_ALL, scene,
            )
            if scene_flags_wireframe:
                scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = True

            _build_scene_geoms(scene)

            mujoco.mjr_render(
                mujoco.MjrRect(0, 0, render_half_w, render_h),
                scene, self._scene_renderer._mjr_context,
            )
            rgb = np.empty(
                (render_h, render_half_w, 3), dtype=np.uint8
            )
            mujoco.mjr_readPixels(
                rgb, None,
                mujoco.MjrRect(0, 0, render_half_w, render_h),
                self._scene_renderer._mjr_context,
            )
            return np.flipud(rgb)

        try:
            rgb_solid = _render_view(transparent=False)
            rgb_xray = _render_view(transparent=True)

            img_left = _Image.fromarray(rgb_solid)
            img_right = _Image.fromarray(rgb_xray)

            img_left = img_left.resize(
                (target_half_w, target_h), _Image.LANCZOS
            )
            img_right = img_right.resize(
                (target_half_w, target_h), _Image.LANCZOS
            )

            merged = _Image.new("RGB", (target_w, target_h))
            merged.paste(img_left, (0, 0))
            merged.paste(img_right, (target_half_w, 0))

            font_size = max(target_h // 25, 8)
            try:
                font = _ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/"
                    "DejaVuSansMono.ttf", font_size,
                )
            except OSError:
                font = _ImageFont.load_default()

            if text:
                draw = _ImageDraw.Draw(merged)
                max_chars = target_w // (font_size * 0.6)
                lines = []
                for line in text.split("\n"):
                    while len(line) > max_chars:
                        lines.append(line[:int(max_chars)])
                        line = line[int(max_chars):]
                    lines.append(line)
                y_pos = 5
                for line in lines[:6]:
                    draw.text(
                        (5, y_pos), line, fill="white", font=font
                    )
                    y_pos += font_size + 2

            draw = _ImageDraw.Draw(merged)
            label_font_size = max(font_size - 2, 8)
            try:
                label_font = _ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/"
                    "DejaVuSansMono.ttf", label_font_size,
                )
            except OSError:
                label_font = font
            draw.text(
                (5, target_h - label_font_size - 5), "SOLID",
                fill="white", font=label_font,
            )
            draw.text(
                (target_half_w + 5, target_h - label_font_size - 5),
                "X-RAY", fill="white", font=label_font,
            )

            merged.save(filepath, format="PNG")

        except Exception:
            logger.debug(
                "MuJoCo render failed for %s", filepath, exc_info=True
            )

    def save_mujoco_frame(self, filepath: str, save_depth: bool = False):
        from PIL import Image
        mj_forward(self._sim.model, self._sim.data)
        cam_name = f"{self._agent_id_local}.{self._sensor_id_local}"
        res = Resolution2D(width=self._sensor_w, height=self._sensor_h)
        renderer = self._sim.renderer_for_res(res)
        renderer.update_scene(self._sim.data, camera=cam_name)
        rgb = renderer.render()
        img = Image.fromarray(rgb).resize((256, 256), Image.NEAREST)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        img.save(filepath)
        if save_depth:
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            d_min, d_max = depth.min(), depth.max()
            if d_max > d_min:
                dn = (
                    (depth - d_min) / (d_max - d_min) * 255
                ).astype(np.uint8)
            else:
                dn = np.zeros_like(depth, dtype=np.uint8)
            Image.fromarray(dn, "L").resize(
                (256, 256), Image.NEAREST
            ).save(filepath.replace(".png", "_depth.png"))

    def save_mujoco_scene(
        self, filepath: str,
        agent_pos_cad_mm: np.ndarray,
        goal_pos_cad_mm: np.ndarray,
        trail_positions_mj_mm: list = None,
    ):
        """Render MuJoCo scene with agent/goal/trail at 256x256."""
        mj_forward(self._sim.model, self._sim.data)

        if self._scene_renderer is None:
            self._scene_renderer = mujoco.Renderer(
                self._sim.model,
                height=self._scene_res[1],
                width=self._scene_res[0],
            )

        agent_m = np.array(self._embodiment.position, dtype=float)
        goal_m = (
            self._current_goal[:3] / MM_PER_M
            if self._current_goal is not None
            else None
        )

        max_ext = float(max(self._mj_extents_mm)) / MM_PER_M
        sphere_size = max_ext * 0.03
        trail_size = sphere_size * 0.25

        if goal_m is not None:
            midpoint = (agent_m + goal_m) / 2
        else:
            midpoint = agent_m

        cam_dist = max_ext * 1.3
        to_agent = agent_m.copy()
        to_agent[2] = 0
        ta_len = np.linalg.norm(to_agent)
        azimuth = (
            np.degrees(np.arctan2(to_agent[1], to_agent[0]))
            if ta_len > 1e-5 else 135
        )

        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = midpoint
        camera.distance = cam_dist
        camera.azimuth = azimuth + 90
        camera.elevation = -25

        max_trail = 50
        scene = mujoco.MjvScene(
            self._sim.model, maxgeom=max_trail + 50
        )
        mujoco.mjv_updateScene(
            self._sim.model, self._sim.data,
            mujoco.MjvOption(), None,
            camera, mujoco.mjtCatBit.mjCAT_ALL, scene,
        )

        if trail_positions_mj_mm:
            trail = trail_positions_mj_mm
            if len(trail) > max_trail:
                step = len(trail) // max_trail
                trail = trail[::step]
            for t_pos_mm in trail:
                if scene.ngeom >= scene.maxgeom:
                    break
                t_m = np.array(t_pos_mm[:3], dtype=float) / MM_PER_M
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    [trail_size, 0, 0], t_m,
                    np.eye(3).flatten(),
                    [1.0, 0.65, 0.0, 0.8],
                )
                scene.ngeom += 1

        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                [sphere_size, 0, 0], agent_m,
                np.eye(3).flatten(),
                [0.2, 0.2, 1.0, 1.0],
            )
            scene.ngeom += 1

        if goal_m is not None and scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                [sphere_size * 1.3, 0, 0], goal_m,
                np.eye(3).flatten(),
                [0.2, 1.0, 0.2, 1.0],
            )
            scene.ngeom += 1

        if scene.ngeom < scene.maxgeom:
            w, x, y, z = self._embodiment.rotation
            rot = Rot.from_quat([x, y, z, w])
            fwd = rot.apply([0, 0, -1])
            gaze_end = agent_m + fwd * sphere_size * 5
            midpt = (agent_m + gaze_end) / 2
            d = gaze_end - agent_m
            length = float(np.linalg.norm(d))
            if length > 1e-8:
                d /= length
                za = np.array([0, 0, 1.0])
                v = np.cross(za, d)
                c = float(np.dot(za, d))
                if abs(c + 1) < 1e-6:
                    rm = np.diag([-1.0, -1.0, 1.0])
                elif np.linalg.norm(v) < 1e-8:
                    rm = np.eye(3)
                else:
                    vx = np.array([
                        [0, -v[2], v[1]],
                        [v[2], 0, -v[0]],
                        [-v[1], v[0], 0],
                    ])
                    rm = np.eye(3) + vx + vx @ vx / (1 + c)
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    [sphere_size * 0.15, length / 2, 0],
                    midpt, rm.flatten(),
                    [1.0, 0.0, 0.0, 1.0],
                )
                scene.ngeom += 1

        w, h = self._scene_res
        mujoco.mjr_render(
            mujoco.MjrRect(0, 0, w, h),
            scene, self._scene_renderer._mjr_context,
        )
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(
            rgb, None,
            mujoco.MjrRect(0, 0, w, h),
            self._scene_renderer._mjr_context,
        )
        rgb = np.flipud(rgb)

        from PIL import Image as _Img, ImageDraw as _Draw
        img = _Img.fromarray(rgb)
        draw = _Draw.Draw(img)
        dist = float(np.linalg.norm(
            agent_pos_cad_mm - goal_pos_cad_mm
        ))
        draw.text((10, 10), f"dist={dist:.1f}mm", fill="white")

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        img.save(filepath)

    def close(self):
        if self._scene_renderer is not None:
            try:
                self._scene_renderer.close()
            except Exception:
                pass
            self._scene_renderer = None
        if self._owns_sim and self._sim is not None:
            self._sim.close()
            self._sim = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
