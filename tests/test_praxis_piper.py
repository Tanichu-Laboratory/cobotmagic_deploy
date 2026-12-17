"""Praxis-1 ViFailback deployment: rig-frame mapping, views, gripper and mock server.

The data checks use the fine-tune data and its ViFailback source when present
(skipped elsewhere). Run in the Praxis env (praxis checks) or the OpenWAM env
(pyarrow for the data checks); every test skips what its env lacks.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from cobotmagic_deployment.common.praxis_piper import (commands_to_bridge, crop_to_aspect,
                                                        gripper_physical_to_rig, gripper_rig_to_physical,
                                                        piper_eef_to_rig, request_observation,
                                                        request_views, rig_geometry, rig_to_piper_eef)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "cobotmagic_deployment/configs/config_praxis_piper.yaml"
GRIP = {"closed": [0.0, 0.0], "open": [0.06558, 0.06558], "model_closed": [0.0, 0.0],
        "model_open": [0.0992, 0.0992], "sensor_tolerance": 0.005}
GEOM = rig_geometry(None)
DATA = Path("/workspace/dataset/vifailback_succ_praxis15_20261204")
SOURCE = Path("/workspace/dataset/ViFailback/vifailback_lerobot_eef_clean")


def header():
    return {"current_eef_left": [0.2, -0.1, 0.3, 0.3, -0.5, 0.7, 0.0],
            "current_eef_right": [0.1, 0.05, 0.25, -0.2, 0.9, -0.4, 0.06558]}


def obs_to_rows(obs, n=3):
    rows = []
    for _ in range(n):
        row = {}
        for side in ("left", "right"):
            pose = obs[f"robot_state.{side}.ee_pose"].astype(np.float64)
            rot = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
            row[f"robot_command.{side}"] = {"pose": np.r_[pose[:3], rot.reshape(-1)]}
            row[f"target_grip.{side}"] = float(obs[f"grip.{side}"][0])
        rows.append(row)
    return rows


def test_rig_frame_roundtrip():
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        eef = np.c_[rng.uniform(-0.2, 0.4, (20, 3)), rng.uniform(-1.2, 1.2, (20, 3))]
        xyz, rot = zip(*(piper_eef_to_rig(e, side, GEOM) for e in eef))
        back = rig_to_piper_eef(np.array(xyz), np.array(rot), side, GEOM)
        np.testing.assert_allclose(back[:, :3], eef[:, :3], atol=1e-9)
        np.testing.assert_allclose(Rotation.from_euler("xyz", back[:, 3:]).as_matrix(),
                                   Rotation.from_euler("xyz", eef[:, 3:]).as_matrix(), atol=1e-9)


def test_tcp_and_mount_offsets():
    # Identity orientation: the TCP is 0.117 m along +z, plus the mount.
    xyz, rot = piper_eef_to_rig([0.1, 0.0, 0.2, 0, 0, 0], "left", GEOM)
    np.testing.assert_allclose(xyz, [0.4, 0.3, 0.2 + 0.117 + 0.361])
    np.testing.assert_allclose(rot, np.eye(3))
    xyz, _ = piper_eef_to_rig([0.1, 0.0, 0.2, 0, 0, 0], "right", GEOM)
    np.testing.assert_allclose(xyz, [0.4, -0.3, 0.678])


def test_gripper_convention():
    # Rig grip: 0 = fully open, 1 = closed; ViFailback opening 0.0992 = physical 0.06558.
    assert gripper_physical_to_rig(0.06558, 0, GRIP, GEOM) == pytest.approx(0.0)
    assert gripper_physical_to_rig(0.0, 1, GRIP, GEOM) == pytest.approx(1.0)
    assert gripper_physical_to_rig(0.03279, 0, GRIP, GEOM) == pytest.approx(0.5)
    np.testing.assert_allclose(gripper_rig_to_physical(np.array([0.0, 0.5, 1.0, 1.2, -0.1]), 0, GRIP, GEOM),
                               [0.06558, 0.03279, 0.0, 0.0, 0.06558])
    with pytest.raises(ValueError):
        gripper_physical_to_rig(0.08, 0, GRIP, GEOM)


def test_request_observation_and_commands_roundtrip():
    obs = request_observation(header(), GRIP, GEOM)
    for side in ("left", "right"):
        assert obs[f"robot_state.{side}.ee_pose"].shape == (7,)
        assert np.linalg.norm(obs[f"robot_state.{side}.ee_pose"][3:]) == pytest.approx(1.0, abs=1e-6)
    actions = commands_to_bridge(obs_to_rows(obs), GRIP, GEOM)
    assert actions.shape == (3, 14)
    for i, side in enumerate(("left", "right")):
        expected = np.asarray(header()["current_eef_" + side])
        np.testing.assert_allclose(actions[0, 7 * i:7 * i + 3], expected[:3], atol=1e-5)
        np.testing.assert_allclose(Rotation.from_euler("xyz", actions[0, 7 * i + 3:7 * i + 6]).as_matrix(),
                                   Rotation.from_euler("xyz", expected[3:6]).as_matrix(), atol=1e-5)
        assert actions[0, 7 * i + 6] == pytest.approx(expected[6], abs=1e-6)


def test_views_are_cropped_to_16_10():
    image = np.zeros((480, 640, 3), np.uint8)
    image[40:440] = 255
    views = request_views({"front": image, "left": image, "right": image})
    assert views["image.exterior"].shape == (400, 640, 3)
    assert views["image.exterior"].min() == 255  # exactly the centre rows
    assert crop_to_aspect(np.zeros((600, 1200, 3), np.uint8)).shape == (600, 960, 3)


def test_views_fit_the_checkpoint_tiles():
    bimanual = pytest.importorskip("praxis.bimanual")
    views = request_views({k: np.zeros((480, 640, 3), np.uint8) for k in ("front", "left", "right")})
    clip = bimanual.canvas_clip({v: views[k][None] for v, k in (
        ("top_left", "image.exterior"), ("wrist_left", "image.wrist_left"), ("wrist_right", "image.wrist_right"))})
    assert tuple(clip.shape) == (1, 3, 1, 256, 1248)


def test_praxis_relative_actions_decode_to_bridge():
    # Identity relative actions (praxis rel20_to_wire) return the request pose.
    bimanual = pytest.importorskip("praxis.bimanual")
    obs = request_observation(header(), GRIP, GEOM)
    pose16 = bimanual.extract_pose16(obs)
    rel = np.zeros((21, 20), np.float32)
    for lo in (0, 10):
        rel[:, lo + 3:lo + 9] = [1, 0, 0, 0, 1, 0]
        rel[:, lo + 9] = pose16[7 if lo == 0 else 15]
    actions = commands_to_bridge(bimanual.rel20_to_wire(rel, pose16), GRIP, GEOM)
    expected = np.r_[header()["current_eef_left"], header()["current_eef_right"]]
    np.testing.assert_allclose(actions[:, [0, 1, 2, 7, 8, 9]], np.repeat(expected[None, [0, 1, 2, 7, 8, 9]], 21, 0),
                               atol=2e-5)
    np.testing.assert_allclose(actions[:, [6, 13]], np.repeat(expected[None, [6, 13]], 21, 0), atol=1e-5)


@pytest.mark.skipif(not (DATA / "poses").is_dir() or not SOURCE.is_dir(), reason="fine-tune data not present")
@pytest.mark.parametrize("episode", [921, 3964])
def test_mapping_reproduces_fine_tune_data(episode):
    """ViFailback EEF -> rig frame agrees with the fine-tune's converted poses."""
    pq = pytest.importorskip("pyarrow.parquet")
    path = next(SOURCE.glob(f"data/*/episode_{episode:06d}.parquet"))
    table = pq.read_table(path, columns=["observation.state", "action.eef"]).to_pydict()
    eef = np.asarray(table["action.eef"], dtype=np.float64)
    state = np.asarray(table["observation.state"], dtype=np.float64)
    cmd = np.load(DATA / f"poses/ep_{episode:06d}.npz")["cmd16"]
    obs = np.load(DATA / f"poses/ep_{episode:06d}.npz")["obs16"]
    # 30 Hz source, 15 Hz rows; cmd16 row k is action.eef frame 2k + 2.
    idx = np.arange(len(cmd)) * 2 + 2
    keep = idx < len(eef)
    for arm, side in enumerate(("left", "right")):
        src = eef[idx[keep], 8 * arm:8 * arm + 8]
        euler = Rotation.from_quat(src[:, 3:7]).as_euler("xyz")
        xyz, rot = zip(*(piper_eef_to_rig(np.r_[p[:3], e], side, GEOM) for p, e in zip(src, euler)))
        dst = cmd[keep][:, 8 * arm:8 * arm + 8]
        assert np.abs(np.array(xyz) - dst[:, :3]).max() < 0.006
        angle = (Rotation.from_matrix(np.array(rot)).inv() * Rotation.from_quat(dst[:, [4, 5, 6, 3]])).magnitude()
        assert angle.max() < np.deg2rad(1.0)
    # obs16 grip = 1 - observation.state gripper / 0.0992 (same 15 Hz rows).
    rows = np.arange(len(obs)) * 2
    rows = rows[rows < len(state)]
    for arm in range(2):
        np.testing.assert_allclose(obs[: len(rows), 8 * arm + 7], 1 - state[rows, 7 * arm + 6] / 0.0992, atol=0.03)


def test_mock_server_returns_current_pose():
    from cobotmagic_deployment.servers.policy_server_praxis_piper import PraxisPiperPolicy, test_observation

    cfg = yaml.safe_load(CONFIG.read_text())
    policy = PraxisPiperPolicy(cfg, mock=True)
    h, images = test_observation(cfg)
    actions = policy.predict(h, images)
    assert actions.shape == (21, 14) and np.isfinite(actions).all()
    np.testing.assert_allclose(actions[0, :3], h["current_eef_left"][:3], atol=1e-5)
    np.testing.assert_allclose(actions[0, 6], h["current_eef_left"][6], atol=1e-6)


def test_config_rejects_unsupported_settings():
    from cobotmagic_deployment.servers.policy_server_praxis_piper import check_config

    cfg = yaml.safe_load(CONFIG.read_text())
    check_config(cfg)
    for path, value in ((("ros", "policy_gripper_input", "mode"), "commanded"),
                        (("praxis", "session", "max_context_chunks"), 1),
                        (("ros", "action_mode"), "absolute")):
        bad = yaml.safe_load(CONFIG.read_text())
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            check_config(bad)
