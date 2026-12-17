"""OpenWAM Piper checkpoints served with the CobotMagic ZMQ protocol."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from cobotmagic_deployment.common.openwam_piper import (actions_to_bridge, check_gripper_input_mode,
                                                        check_gripper_model_range, request_state,
                                                        validate_checkpoint, gripper_action_open_normalized)
from cobotmagic_deployment.common.policy_server_protocol import bind_server
from cobotmagic_deployment.common.policy_server_runtime import serve

LOG = logging.getLogger("openwam_piper")


class OpenWAMPiperPolicy:
    action_mode = "eef_absolute"
    video_enabled = False
    video_dir = video_pid = video_joiner = None

    def __init__(self, cfg, mock=False):
        self.cfg = cfg
        self.options = cfg["openwam"]
        self.mock = mock
        gain = gripper_action_open_normalized(self.options["gripper"])
        hysteresis = cfg["ros"].get("gripper_hysteresis", {})
        if hysteresis.get("enabled", False):
            if gain != 1.0:
                raise ValueError("gripper_hysteresis requires action_open_normalized=1.0")
            for endpoint in ("closed", "open"):
                if not np.array_equal(hysteresis[endpoint], self.options["gripper"][endpoint]):
                    raise ValueError("server and gripper_hysteresis endpoints must match")
        if cfg["ros"]["action_mode"] != "eef_absolute":
            raise ValueError("OpenWAM Piper requires eef_absolute")
        checkpoint = Path(self.options["checkpoint_path"])
        training = yaml.safe_load((checkpoint / "config.yaml").read_text())
        validate_checkpoint(training)
        check_gripper_input_mode(training["dataloader"], cfg["ros"])
        # OpenWAM itself requires this file for real weights; mock fixtures may omit it.
        stats_path = checkpoint / "normalization_stats.npy"
        if stats_path.exists():
            stats = np.load(stats_path, allow_pickle=True)
            check_gripper_model_range(stats.item() if stats.dtype == object else stats, self.options["gripper"])
        self.model_horizon = int(training["dataloader"]["num_frames"]) - 1
        if self.model_horizon < 1:
            raise ValueError("checkpoint must define a positive action horizon")
        if mock:
            return
        sys.path.insert(0, self.options["repo_path"])
        from omegaconf import OmegaConf
        from openwam.deploy.server import build_server_from_config
        from openwam.deploy.obs_preprocess import ObsPreprocessor

        deploy = OmegaConf.load(Path(self.options["repo_path"]) / "configs/deploy.yaml")
        deploy.optimization.compile.enabled = bool(self.options["compile"])
        video = self.options.get("video_output", {})
        self.video_enabled = bool(video.get("enabled", False))
        # Checkpoint frames are video_stride source frames apart.
        self.video_fps = float(video.get("fps") or 30.0 / int(training["dataloader"].get("video_stride", 1)))
        self.video_root = Path(video.get("dir", "logs/openwam_videos")) / time.strftime("%Y%m%d_%H%M%S")
        self.video_trials = 0
        # VAE decode costs extra latency per chunk; enable only for inspection.
        deploy.optimization.decode_video = self.video_enabled
        deploy.inference.denoise_steps = int(self.options["denoise_steps"])
        deploy.inference.inference_mode = "sync"
        self.server = build_server_from_config(deploy, str(checkpoint),
                                              device=self.options["device"],
                                              ckpt_name=self.options["checkpoint_name"])
        self.preprocess = ObsPreprocessor.from_cfg(self.server.cfg, self.server.engine)

    def predict(self, header, images):
        state = request_state(header, self.options["gripper"])
        if self.mock:
            return actions_to_bridge(np.repeat(state[None], self.model_horizon, axis=0), self.options["gripper"])
        from PIL import Image
        from openwam.dataloader.transforms.multiview import format_prompt_for_inference

        prompt = str(header.get("task_prompt", self.cfg["task_prompt"])).strip()
        if not prompt:
            raise ValueError("task_prompt must not be empty")
        obs = self.preprocess.preprocess({
            "images": {name: Image.fromarray(images[key]) for name, key in (
                ("head_camera", "front"), ("left_wrist_camera", "left"), ("right_wrist_camera", "right"))},
            "prompt": format_prompt_for_inference(prompt), "state": state,
        })
        # The ROS bridge owns receding-horizon execution. Generate exactly one
        # chunk from this observation; do not repeatedly pop a per-step WS buffer.
        result = self.server.engine.generate({"observation": obs, "first_frame_image": [obs["image"]],
                                              "prompt": obs["prompt"], "proprio": state})
        if self.video_enabled:
            self._save_video(result.get("video"), images, prompt, header.get("client_pid"))
        actions = result["actions"]
        if hasattr(actions, "detach"):
            actions = actions.detach().float().cpu().numpy()
        # Preserve every generated step. Only the ROS bridge selects how many
        # to execute with open_loop_steps; that setting is not a server input.
        return actions_to_bridge(actions, self.options["gripper"])

    def _start_trial(self, pid):
        # A new bridge process is a new trial.
        self.video_pid = pid
        name = "warmup" if pid is None else f"trial_{self.video_trials:03d}_pid{pid}"
        self.video_trials += pid is not None
        self.video_dir = self.video_root / name
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.video_count = 0

    def _write_trial_video(self, video_dir):
        # Rebuild trial.mp4 from every chunk so far by stream copy (no re-encode),
        # then rename: it is always a complete file even if the bridge or server dies.
        import subprocess
        import imageio_ffmpeg

        chunks = sorted(video_dir.glob("chunk_*.mp4"))
        listing = video_dir / "trial_chunks.txt"
        listing.write_text("".join(f"file '{chunk.name}'\n" for chunk in chunks))
        tmp = video_dir / "trial.tmp.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", str(tmp)], check=True, capture_output=True)
        tmp.replace(video_dir / "trial.mp4")

    def _join_trial_video(self, video_dir):
        try:
            self._write_trial_video(video_dir)
        except Exception:
            LOG.exception("failed to join trial video in %s", video_dir)

    def _save_video(self, frames, images, prompt, pid):
        # Inspection output only: a write failure must not drop the action chunk.
        try:
            import imageio.v2 as imageio

            if self.video_dir is None or pid != self.video_pid:
                self._start_trial(pid)
            if not frames:
                raise ValueError("model returned no decoded video")
            frames = [np.asarray(frame.convert("RGB")) for frame in frames]
            path = self.video_dir / f"chunk_{self.video_count:05d}.mp4"
            self.video_count += 1
            imageio.mimwrite(path, frames, fps=self.video_fps, macro_block_size=1)
            # One worker, in request order: rebuild cost grows with the trial and
            # must not add to policy latency.
            if self.video_joiner is None:
                from concurrent.futures import ThreadPoolExecutor
                self.video_joiner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openwam_video")
            self.video_joiner.submit(self._join_trial_video, self.video_dir)
            # Raw request cameras, for comparing the prediction against its input.
            imageio.imwrite(path.with_suffix(".input.jpg"),
                            np.concatenate([images[key] for key in ("front", "left", "right")], axis=1))
            path.with_suffix(".json").write_text(json.dumps({"prompt": prompt, "client_pid": pid,
                                                             "frames": len(frames), "fps": self.video_fps,
                                                             "time": time.time()}))
            LOG.info("saved predicted video %s (%d frames)", path, len(frames))
        except Exception:
            LOG.exception("failed to save predicted video")


def test_observation(cfg):
    opened = cfg["openwam"]["gripper"]["open"]
    header = {"task_prompt": cfg["task_prompt"], "control_hz": cfg["ros"]["rate_hz"],
              "current_eef_left": [0.20, 0, 0.20, 0, 0.5, 0, opened[0]],
              "current_eef_right": [0.20, 0, 0.20, 0, 0.5, 0, opened[1]]}
    images = {key: np.zeros((480, 640, 3), dtype=np.uint8) for key in ("front", "left", "right")}
    return header, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "configs" / "config_openwam_piper.yaml")
    parser.add_argument("--bind", default="", help="Override zmq.server_bind from config YAML")
    parser.add_argument("--mock", action="store_true", help="serve current EEF state as actions without loading weights")
    parser.add_argument("--startup-test", action="store_true", help="infer once without ROS or a listening socket, then exit")
    parser.add_argument("--denoise-steps", type=int, help="Override openwam.denoise_steps")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.bind:
        cfg["zmq"]["server_bind"] = args.bind
    if args.denoise_steps is not None:
        cfg["openwam"]["denoise_steps"] = args.denoise_steps
    # Reserve the endpoint before loading 25GB of weights. Keeping the bound
    # socket avoids a check-then-bind race with another server starting up.
    sock = None
    if not args.startup_test:
        import zmq
        try:
            sock, kind = bind_server(cfg["zmq"]["server_bind"], cfg["zmq"]["socket_type"])
        except zmq.ZMQError as exc:
            if exc.errno == zmq.EADDRINUSE:
                parser.exit(2, f"Port already in use: {cfg['zmq']['server_bind']}. "
                            "Stop the existing policy server before restarting. "
                            "Model loading was skipped.\n")
            raise
    try:
        policy = OpenWAMPiperPolicy(cfg, mock=args.mock)
        if args.startup_test or cfg["openwam"].get("warmup", True):
            start = time.monotonic()
            actions = policy.predict(*test_observation(cfg))
            print(json.dumps({"mock": args.mock, "shape": list(actions.shape),
                              "finite": bool(np.isfinite(actions).all()), "seconds": time.monotonic() - start}), flush=True)
        if args.startup_test:
            return
        LOG.info("READY %s %s", kind, cfg["zmq"]["server_bind"])
        serve(policy, sock, name="openwam", action_mode=policy.action_mode,
              control_hz=float(cfg["ros"]["rate_hz"]), verbose=False,
              on_error=lambda exc: LOG.exception("request failed"))
    except KeyboardInterrupt:
        pass
    finally:
        if sock is not None:
            sock.close(linger=0)


if __name__ == "__main__":
    main()
