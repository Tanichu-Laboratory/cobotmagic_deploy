"""Praxis-1 (praxis-1-yam + ViFailback LoRA) served with the CobotMagic ZMQ protocol.

The bridge runs in ``eef_absolute`` mode: it sends the three cameras and the
per-arm base EEF poses (``/puppet/end_pose_*``) and turns the returned EEF
targets into joint commands with its IK. This server converts the request into
the Praxis bimanual observation (rig frame, 16:10 views; see
``common/praxis_piper.py``), runs one ``PraxisPipeline`` session step and
returns every command row of the chunk (21 rows at 15 Hz for a context-free
call). The bridge alone chooses how many rows to execute (``open_loop_steps``).

Context: the bridge sends one frame per request, not the frame stack of the
executed chunk that Praxis' observed context needs, so the session runs
context-free (``max_context_chunks: 0``): every call is a depth-0 window.

Run with the Praxis environment::

    bash scripts/serve_praxis_piper.sh                       # real model
    bash scripts/serve_praxis_piper.sh --mock --startup-test # no weights, no GPU
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from cobotmagic_deployment.common.praxis_piper import (commands_to_bridge, request_observation,
                                                        request_views, rig_geometry)
from cobotmagic_deployment.common.policy_server_protocol import bind_server
from cobotmagic_deployment.common.policy_server_runtime import serve

LOG = logging.getLogger("praxis_piper")
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
# Rows of a depth-0 chunk (the first chunk of a context window).
MOCK_ROWS = 21


def check_config(cfg: dict[str, Any]) -> None:
    if cfg.get("policy_backend") != "praxis":
        raise ValueError(f"policy_backend must be 'praxis', got {cfg.get('policy_backend')!r}")
    ros = cfg["ros"]
    if ros["action_mode"] != "eef_absolute":
        raise ValueError("Praxis Piper requires ros.action_mode: eef_absolute")
    if not ros.get("eef_ik", {}).get("enabled", False):
        raise ValueError("Praxis Piper requires ros.eef_ik.enabled: true")
    mode = str(ros.get("policy_gripper_input", {}).get("mode", "measured")).lower()
    if mode != "measured":
        # The fine-tune's proprio gripper is ViFailback observation.state (measured).
        raise ValueError("Praxis Piper was trained on the measured gripper; set "
                         "ros.policy_gripper_input.mode: measured")
    session = cfg["praxis"].get("session", {})
    if int(session.get("max_context_chunks", 0)) != 0:
        raise ValueError("praxis.session.max_context_chunks must be 0: the bridge sends one frame per "
                         "request, not the executed frame stack that observed context needs")
    hysteresis = ros.get("gripper_hysteresis", {})
    if hysteresis.get("enabled", False):
        for endpoint in ("closed", "open"):
            if not np.allclose(hysteresis[endpoint], cfg["praxis"]["gripper"][endpoint]):
                raise ValueError("ros.gripper_hysteresis and praxis.gripper endpoints must match")


class PraxisPiperPolicy:
    action_mode = "eef_absolute"

    def __init__(self, cfg: dict[str, Any], mock: bool = False) -> None:
        check_config(cfg)
        self.cfg = cfg
        self.options = cfg["praxis"]
        self.gripper = self.options["gripper"]
        self.geometry = rig_geometry(self.options.get("rig_frame"))
        self.mock = mock
        self.session = None
        self.session_pid: Any = None
        self.session_prompt = ""
        self.requests = 0
        if mock:
            return
        repo = self.options.get("repo_path")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        from praxis.compile_cache import configure_compile_cache

        # Before torch is imported (see praxis/compile_cache.py).
        os.environ.setdefault("PRAXIS_CACHE_DIR", str(self.options.get("compile_cache_dir",
                                                                         "/workspace/.cache/praxis")))
        configure_compile_cache()
        import torch
        from praxis.model import SamplerSettings
        from praxis.pipeline import PraxisPipeline

        self.torch = torch
        checkpoint = Path(self.options["checkpoint_path"])
        if not (checkpoint / "config.json").exists():
            raise FileNotFoundError(f"{checkpoint} is not a praxis checkpoint; merge the LoRA first "
                                    "(cobotmagic_deployment/tools/merge_praxis_lora.py)")
        started = time.monotonic()
        self.pipe = PraxisPipeline(
            checkpoint=checkpoint,
            vae_weights=self.options["vae_weights"],
            text_encoder=self.options["text_encoder"],
            device=self.options.get("device", "cuda"),
            decoder_attention_backend=self.options.get("decoder_attention_backend"),
            encoder_attention_backend=self.options.get("encoder_attention_backend"),
            sampler=SamplerSettings.from_config(dict(self.options.get("sampler") or {})),
        )
        if self.pipe.embodiment != "bimanual":
            raise ValueError(f"{checkpoint} is a {self.pipe.embodiment!r} checkpoint, not bimanual")
        LOG.info("loaded %s on %s in %.1f s, sampler %s", checkpoint, self.pipe.device,
                 time.monotonic() - started, self.pipe.sampler)

    # -- session -----------------------------------------------------------------
    def _open_session(self, prompt: str) -> None:
        s = self.options.get("session", {})
        self.session = self.pipe.session(
            prompt=prompt,
            seed=int(s.get("seed", 0)),
            max_context_chunks=0,
            control_mode="none",
            exec_horizon=None,
            skip_last_video=bool(s.get("skip_video_decoder", True)),
        )
        self.session_prompt = prompt

    def _prompt(self, header: dict[str, Any]) -> str:
        prompt = str(header.get("task_prompt") or self.cfg["task_prompt"]).strip()
        if not prompt:
            raise ValueError("task_prompt must not be empty")
        return prompt

    # -- inference ---------------------------------------------------------------
    def predict(self, header: dict[str, Any], images: dict[str, np.ndarray]) -> np.ndarray:
        obs = request_observation(header, self.gripper, self.geometry)
        obs.update(request_views(images))
        prompt = self._prompt(header)
        if self.mock:
            # The current pose, through the full rig-frame round trip.
            rows = []
            for _ in range(MOCK_ROWS):
                row = {}
                for side in ("left", "right"):
                    pose = obs[f"robot_state.{side}.ee_pose"].astype(np.float64)
                    w, x, y, z = pose[3:7]
                    rot = Rotation.from_quat([x, y, z, w]).as_matrix()
                    row[f"robot_command.{side}"] = {"pose": np.r_[pose[:3], rot.reshape(-1)]}
                    row[f"target_grip.{side}"] = float(obs[f"grip.{side}"][0])
                rows.append(row)
            return commands_to_bridge(rows, self.gripper, self.geometry)

        pid = header.get("client_pid")
        if self.session is None or pid != self.session_pid or bool(header.get("episode_start")):
            self._open_session(prompt)
            self.session_pid = pid
            LOG.info("new session (client pid %s, prompt %r)", pid, prompt)
        obs["task"] = prompt
        started = time.perf_counter()
        result = self.session.step(obs)
        if self.pipe.device.type == "cuda":
            self.torch.cuda.synchronize(self.pipe.device)
        elapsed = time.perf_counter() - started
        actions = commands_to_bridge(result.commands, self.gripper, self.geometry)
        self.requests += 1
        if self.options.get("log_every_request", True):
            grips = actions[:, [6, 13]]
            LOG.info("request %d: depth %d seed %d rows %d infer %.3f s | grip L %.4f..%.4f R %.4f..%.4f",
                     self.requests, result.depth, result.seed, len(actions), elapsed,
                     grips[:, 0].min(), grips[:, 0].max(), grips[:, 1].min(), grips[:, 1].max())
        return actions

    def warmup(self) -> None:
        """Compile the kernels of the configured prompt before the robot's first call."""
        header, images = test_observation(self.cfg)
        for _ in range(int(self.options.get("warmup_calls", 2))):
            started = time.monotonic()
            actions = self.predict(dict(header, client_pid="warmup"), images)
            LOG.info("warmup call: %.1f s, shape %s", time.monotonic() - started, actions.shape)
        self.session = None


def test_observation(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """A synthetic request inside the ViFailback workspace (open grippers)."""
    opened = cfg["praxis"]["gripper"]["open"]
    header = {"task_prompt": cfg["task_prompt"], "control_hz": cfg["ros"]["rate_hz"], "episode_start": True,
              "current_eef_left": [0.25, 0.0, 0.20, 0.0, 1.2, 0.0, opened[0]],
              "current_eef_right": [0.25, 0.0, 0.20, 0.0, 1.2, 0.0, opened[1]]}
    rng = np.random.default_rng(0)
    images = {key: rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for key in ("front", "left", "right")}
    return header, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG_DIR / "config_praxis_piper.yaml"))
    parser.add_argument("--bind", default="", help="override zmq.server_bind")
    parser.add_argument("--device", default="", help="override praxis.device, e.g. cuda:1")
    parser.add_argument("--checkpoint", default="", help="override praxis.checkpoint_path")
    parser.add_argument("--mock", action="store_true", help="echo the current EEF pose without loading weights")
    parser.add_argument("--startup-test", action="store_true",
                        help="infer once on a synthetic request without a socket, then exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.bind:
        cfg["zmq"]["server_bind"] = args.bind
    if args.device:
        cfg["praxis"]["device"] = args.device
    if args.checkpoint:
        cfg["praxis"]["checkpoint_path"] = args.checkpoint
    check_config(cfg)
    # Reserve the endpoint before loading ~60 GB of weights.
    sock = kind = None
    if not args.startup_test:
        import zmq
        try:
            sock, kind = bind_server(cfg["zmq"]["server_bind"], cfg["zmq"]["socket_type"])
        except zmq.ZMQError as exc:
            if exc.errno == zmq.EADDRINUSE:
                parser.exit(2, f"Port already in use: {cfg['zmq']['server_bind']}. Stop the existing "
                            "policy server first. Model loading was skipped.\n")
            raise
    try:
        policy = PraxisPiperPolicy(cfg, mock=args.mock)
        if args.startup_test:
            header, images = test_observation(cfg)
            started = time.monotonic()
            actions = policy.predict(header, images)
            print(json.dumps({"mock": args.mock, "shape": list(actions.shape),
                              "finite": bool(np.isfinite(actions).all()),
                              "first_left": np.round(actions[0, :7], 4).tolist(),
                              "first_right": np.round(actions[0, 7:], 4).tolist(),
                              "seconds": round(time.monotonic() - started, 3)}), flush=True)
            return
        if not args.mock and cfg["praxis"].get("warmup", True):
            policy.warmup()
        LOG.info("READY %s %s", kind, cfg["zmq"]["server_bind"])
        serve(policy, sock, name="praxis", action_mode=policy.action_mode,
              control_hz=float(cfg["ros"]["rate_hz"]), verbose=False,
              on_error=lambda exc: LOG.exception("request failed"))
    except KeyboardInterrupt:
        pass
    finally:
        if sock is not None:
            sock.close(linger=0)


if __name__ == "__main__":
    main()
