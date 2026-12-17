"""CobotMagic (dual Piper) <-> Praxis-1 bimanual "rig" frame.

The Praxis-1 ViFailback fine-tune (praxis-1-yam + LoRA, data
``/workspace/dataset/vifailback_succ_praxis15_20261204``) was trained on
ViFailback EEF poses mapped into the YAM rig world frame by ``ft/vfb/vfb_map.py``
(not on this machine). The mapping below was recovered from that converted
data against the source ``vifailback_lerobot_eef_clean`` episodes (max residual
~4 mm over three episodes, rotation residual <1 deg):

* rotation: unchanged (the mounts do not turn the arm frames);
* position: ``rig_xyz = piper_xyz + R @ [0, 0, TCP_OFFSET_M] + mount``, with the
  mounts ``(0.300, +0.300, 0.361)`` (left) and ``(0.300, -0.300, 0.361)``
  (right) and ``TCP_OFFSET_M = 0.117``;
* gripper: ``rig = 1 - opening / 0.0992`` (0 = open, 1 = closed), where
  ``opening`` is the ViFailback ``observation.state`` gripper value.

The ViFailback Piper EEF is the same per-arm base frame as CobotMagic's
``/puppet/end_pose_*`` (the assumption the OpenWAM ViFailback deployment uses).
The bridge sends and receives ``[x, y, z, roll, pitch, yaw, gripper]`` per arm
(extrinsic xyz Euler, physical gripper units).

The views are centre-cropped to 16:10, which matches the training canvas:
640x480 -> 640x400 -> (praxis fit rule) 416x260 -> 416x256, the same pixels as
the conversion's 416x312 resize and centre 256-row crop.

No torch import here: the module is used by the server and by CPU tests.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
TCP_OFFSET_M = 0.117
MOUNTS_M = {"left": (0.300, 0.300, 0.361), "right": (0.300, -0.300, 0.361)}
# ViFailback observation.state gripper value of rig grip 0 (fully open).
RIG_GRIP_FULL_OPEN = 0.0992
VIEW_ASPECT = 16.0 / 10.0


def rig_geometry(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the frame constants, with optional overrides from ``praxis.rig_frame``."""
    cfg = dict(cfg or {})
    mounts = cfg.get("mounts_m", MOUNTS_M)
    out = {
        "tcp_offset_m": float(cfg.get("tcp_offset_m", TCP_OFFSET_M)),
        "mounts_m": {side: np.asarray(mounts[side], dtype=np.float64) for side in SIDES},
        "grip_full_open": float(cfg.get("grip_full_open", RIG_GRIP_FULL_OPEN)),
    }
    for side in SIDES:
        if out["mounts_m"][side].shape != (3,) or not np.isfinite(out["mounts_m"][side]).all():
            raise ValueError(f"rig_frame.mounts_m.{side} must be 3 finite values")
    if not out["grip_full_open"] > 0:
        raise ValueError("rig_frame.grip_full_open must be positive")
    return out


def _endpoints(gripper: Mapping[str, Any], closed_key: str, open_key: str,
               default_closed: float, default_open: float) -> tuple[np.ndarray, np.ndarray]:
    closed = np.asarray(gripper.get(closed_key, [default_closed] * 2), dtype=np.float64)
    opened = np.asarray(gripper.get(open_key, [default_open] * 2), dtype=np.float64)
    if (closed.shape != (2,) or opened.shape != (2,) or not np.isfinite([closed, opened]).all()
            or np.any(np.abs(opened - closed) < 1e-6)):
        raise ValueError(f"gripper {closed_key}/{open_key} must be two distinct finite values per arm")
    return closed, opened


def gripper_physical_to_rig(value: float, arm: int, gripper: Mapping[str, Any], geometry: Mapping[str, Any]) -> float:
    """Physical CobotMagic gripper -> rig grip (0 open, 1 closed)."""
    closed, opened = _endpoints(gripper, "closed", "open", 0.0, 1.0)
    model_closed, model_open = _endpoints(gripper, "model_closed", "model_open", 0.0, geometry["grip_full_open"])
    span = opened[arm] - closed[arm]
    norm = (float(value) - closed[arm]) / span
    tolerance = float(gripper.get("sensor_tolerance", 0.05 * abs(span))) / abs(span)
    if not -tolerance <= norm <= 1 + tolerance:
        raise ValueError(f"{SIDES[arm]} gripper outside calibrated range: {value}")
    opening = model_closed[arm] + np.clip(norm, 0.0, 1.0) * (model_open[arm] - model_closed[arm])
    return float(1.0 - opening / geometry["grip_full_open"])


def gripper_rig_to_physical(grip: np.ndarray, arm: int, gripper: Mapping[str, Any], geometry: Mapping[str, Any]) -> np.ndarray:
    """Rig grip (0 open, 1 closed) -> physical CobotMagic gripper."""
    closed, opened = _endpoints(gripper, "closed", "open", 0.0, 1.0)
    model_closed, model_open = _endpoints(gripper, "model_closed", "model_open", 0.0, geometry["grip_full_open"])
    opening = (1.0 - np.asarray(grip, dtype=np.float64)) * geometry["grip_full_open"]
    norm = np.clip((opening - model_closed[arm]) / (model_open[arm] - model_closed[arm]), 0.0, 1.0)
    return closed[arm] + norm * (opened[arm] - closed[arm])


def piper_eef_to_rig(eef: np.ndarray, side: str, geometry: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``[x, y, z, roll, pitch, yaw]`` per-arm base -> rig ``xyz`` and rotation matrix."""
    eef = np.asarray(eef, dtype=np.float64)
    rot = Rotation.from_euler("xyz", eef[3:6]).as_matrix()
    xyz = eef[:3] + rot[:, 2] * geometry["tcp_offset_m"] + geometry["mounts_m"][side]
    return xyz, rot


def rig_to_piper_eef(xyz: np.ndarray, rot: np.ndarray, side: str, geometry: Mapping[str, Any]) -> np.ndarray:
    """Rig ``(T, 3)`` xyz and ``(T, 3, 3)`` rotations -> ``(T, 6)`` per-arm base xyz + Euler xyz."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rot = np.asarray(rot, dtype=np.float64).reshape(-1, 3, 3)
    base_xyz = xyz - geometry["mounts_m"][side] - rot[:, :, 2] * geometry["tcp_offset_m"]
    return np.concatenate([base_xyz, Rotation.from_matrix(rot).as_euler("xyz")], axis=-1)


def request_observation(header: Mapping[str, Any], gripper: Mapping[str, Any],
                        geometry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Bridge header -> praxis bimanual pose/grip observation entries (rig frame)."""
    obs: dict[str, np.ndarray] = {}
    for arm, side in enumerate(SIDES):
        key = "current_eef_" + side
        if header.get(key) is None:
            raise ValueError(f"Praxis requires {key}; use ros.action_mode=eef_absolute")
        pose = np.asarray(header[key], dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"{key} must be finite xyz+rpy+gripper (7D)")
        xyz, rot = piper_eef_to_rig(pose[:6], side, geometry)
        quat_xyzw = Rotation.from_matrix(rot).as_quat()
        obs[f"robot_state.{side}.ee_pose"] = np.concatenate(
            [xyz, quat_xyzw[[3, 0, 1, 2]]]).astype(np.float32)
        obs[f"grip.{side}"] = np.asarray([gripper_physical_to_rig(pose[6], arm, gripper, geometry)], np.float32)
    return obs


def commands_to_bridge(commands: list[Mapping[str, Any]], gripper: Mapping[str, Any],
                       geometry: Mapping[str, Any]) -> np.ndarray:
    """Praxis bimanual command rows -> bridge ``(T, 14)`` eef_absolute chunk."""
    if not commands:
        raise ValueError("praxis returned no command rows")
    arms = []
    for arm, side in enumerate(SIDES):
        poses = np.stack([np.asarray(row[f"robot_command.{side}"]["pose"], dtype=np.float64) for row in commands])
        grips = np.asarray([row[f"target_grip.{side}"] for row in commands], dtype=np.float64)
        if poses.shape[1] != 12 or not np.isfinite(poses).all() or not np.isfinite(grips).all():
            raise ValueError(f"invalid {side} praxis commands {poses.shape}")
        eef = rig_to_piper_eef(poses[:, :3], poses[:, 3:].reshape(-1, 3, 3), side, geometry)
        arms.append(np.concatenate([eef, gripper_rig_to_physical(grips, arm, gripper, geometry)[:, None]], axis=-1))
    return np.concatenate(arms, axis=-1).astype(np.float32)


def crop_to_aspect(image: np.ndarray, aspect: float = VIEW_ASPECT) -> np.ndarray:
    """Centre-crop an ``HxWx3`` image to ``width / height == aspect``."""
    h, w = image.shape[:2]
    if w / h > aspect:
        new_w = int(round(h * aspect))
        x0 = (w - new_w) // 2
        return np.ascontiguousarray(image[:, x0:x0 + new_w])
    new_h = int(round(w / aspect))
    y0 = (h - new_h) // 2
    return np.ascontiguousarray(image[y0:y0 + new_h])


def request_views(images: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Bridge ``front``/``left``/``right`` RGB -> praxis view keys at 16:10."""
    out = {}
    for key, view in (("front", "image.exterior"), ("left", "image.wrist_left"), ("right", "image.wrist_right")):
        image = np.asarray(images[key])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{key} image must be HxWx3 uint8, got {image.shape} {image.dtype}")
        out[view] = crop_to_aspect(image)
    return out
