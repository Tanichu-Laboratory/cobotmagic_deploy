"""Send observations to the running Praxis ZMQ policy server, without ROS.

Synthetic request (protocol check; works with ``--mock`` servers too)::

    python -m cobotmagic_deployment.tools.smoke_praxis_piper --requests 2

Real ViFailback frame (model check): sends frame ``--frame`` of a training
episode (three cameras, the recorded EEF pose and gripper, the episode's task)
and prints the error of the returned chunk against the recorded trajectory::

    python -m cobotmagic_deployment.tools.smoke_praxis_piper --episode 921 --frame 60
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
import zmq

from cobotmagic_deployment.servers.policy_server_praxis_piper import test_observation

SOURCE = Path("/workspace/dataset/ViFailback/vifailback_lerobot_eef_clean")
META = Path("/workspace/dataset/vifailback_succ_praxis15_20261204/meta.json")
CAMERAS = (("front", "cam_high"), ("left", "cam_left_wrist"), ("right", "cam_right_wrist"))


def episode_request(cfg, episode: int, frame: int):
    """Header, images and the recorded 15 Hz EEF rows (T, 14) after ``frame``."""
    import imageio.v2 as imageio
    import pyarrow.parquet as pq

    path = next(SOURCE.glob(f"data/*/episode_{episode:06d}.parquet"))
    table = pq.read_table(path, columns=["observation.state", "action.eef"]).to_pydict()
    eef = np.asarray(table["action.eef"], dtype=np.float64)
    state = np.asarray(table["observation.state"], dtype=np.float64)
    grip = cfg["praxis"]["gripper"]
    scale = (np.asarray(grip["open"]) - np.asarray(grip["closed"])) / (
        np.asarray(grip["model_open"]) - np.asarray(grip["model_closed"]))

    def eef7(i, arm, gripper):
        pose = eef[i, 8 * arm:8 * arm + 8]
        physical = grip["closed"][arm] + (gripper - grip["model_closed"][arm]) * scale[arm]
        return np.r_[pose[:3], Rotation.from_quat(pose[3:7]).as_euler("xyz"), physical]

    prompt = next(e["prompt"] for e in json.loads(META.read_text())["episodes"] if e["index"] == episode)
    header = {"task_prompt": prompt, "control_hz": cfg["ros"]["rate_hz"], "episode_start": True,
              "client_pid": f"smoke-{episode}-{frame}"}
    for arm, side in enumerate(("left", "right")):
        # The proprio pose the fine-tune saw is action.eef one source frame back.
        header["current_eef_" + side] = eef7(max(frame - 1, 0), arm, state[frame, 7 * arm + 6]).tolist()
    images = {}
    for key, cam in CAMERAS:
        video = next(SOURCE.glob(f"videos/*/observation.images.{cam}/episode_{episode:06d}.mp4"))
        with imageio.get_reader(video, "ffmpeg") as reader:
            images[key] = np.asarray(reader.get_data(frame))
    rows = np.arange(1, 25) * 2 + frame
    rows = rows[rows < len(eef)]
    truth = np.stack([np.r_[eef7(i, 0, eef[i, 7]), eef7(i, 1, eef[i, 15])] for i in rows])
    return header, images, truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "config_praxis_piper.yaml"))
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--episode", type=int, help="ViFailback episode index (fine-tune data)")
    parser.add_argument("--frame", type=int, default=0, help="30 Hz source frame of --episode")
    parser.add_argument("--timeout", type=float, default=300.0, help="reply timeout in seconds")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    truth = None
    if args.episode is None:
        header, images = test_observation(cfg)
        header["client_pid"] = "smoke"
    else:
        header, images, truth = episode_request(cfg, args.episode, args.frame)
    frames = [json.dumps(header).encode()]
    for key in ("front", "left", "right"):
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(images[key], cv2.COLOR_RGB2BGR),
                                [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["ros"].get("jpeg_quality", 95))])
        assert ok
        frames.append(jpeg.tobytes())
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, int(args.timeout * 1000))
    sock.setsockopt(zmq.SNDTIMEO, 10000)
    sock.connect(cfg["zmq"]["client_connect"])
    try:
        for index in range(args.requests):
            header["episode_start"] = index == 0
            frames[0] = json.dumps(header).encode()
            start = time.monotonic()
            sock.send_multipart(frames)
            reply = sock.recv_multipart()
            meta = json.loads(reply[0])
            if "error" in meta:
                raise RuntimeError(meta["error"])
            assert meta["action_mode"] == "eef_absolute" and len(reply) == 3, meta
            steps = meta["chunk_size"]
            left = np.frombuffer(reply[1], dtype=np.float32).reshape(steps, 7)
            right = np.frombuffer(reply[2], dtype=np.float32).reshape(steps, 7)
            assert np.isfinite(left).all() and np.isfinite(right).all()
            for i, arm in enumerate((left, right)):
                g = cfg["praxis"]["gripper"]
                lo, hi = sorted((g["closed"][i], g["open"][i]))
                assert ((arm[:, 6] >= lo - 1e-6) & (arm[:, 6] <= hi + 1e-6)).all()
            out = {"request": index, "seconds": round(time.monotonic() - start, 3), "shape": [steps, 14],
                   "start_left": np.round(left[0], 4).tolist(), "end_left": np.round(left[-1], 4).tolist(),
                   "start_right": np.round(right[0], 4).tolist(), "end_right": np.round(right[-1], 4).tolist()}
            if truth is not None:
                n = min(len(truth), steps)
                pred = np.concatenate([left, right], axis=1)[:n]
                err = np.linalg.norm(pred[:, [0, 1, 2]] - truth[:n, [0, 1, 2]], axis=1), np.linalg.norm(
                    pred[:, [7, 8, 9]] - truth[:n, [7, 8, 9]], axis=1)
                motion = [float(np.linalg.norm(truth[n - 1, s] - truth[0, s])) for s in ([0, 1, 2], [7, 8, 9])]
                out.update({"prompt": header["task_prompt"],
                            "pos_err_mm_mean": [round(float(e.mean()) * 1000, 1) for e in err],
                            "pos_err_mm_last": [round(float(e[-1]) * 1000, 1) for e in err],
                            "recorded_motion_mm": [round(m * 1000, 1) for m in motion],
                            "grip_pred_last": [float(left[n - 1, 6]), float(right[n - 1, 6])],
                            "grip_true_last": [float(truth[n - 1, 6]), float(truth[n - 1, 13])]})
            print(json.dumps(out), flush=True)
    finally:
        sock.close(linger=0)
        ctx.term()


if __name__ == "__main__":
    main()
