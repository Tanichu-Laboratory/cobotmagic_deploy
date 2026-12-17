"""Fold a Praxis-1 LoRA adapter into its base checkpoint (a full praxis checkpoint).

The fine-tune trainer (praxis/train/trainer.py) saves ``trainable.safetensors``
(the bf16 adapters) and, beside it, ``model/``: the base weights with each
adapter folded in by ``praxis.train.lora.merged_state_dict``. Only the adapter
was copied to this machine, so this tool rebuilds ``model/`` the same way:
the same function, the same adapter tensors and the same base, hence the same
bits as the trainer's save.

Run it with the Praxis environment (CPU only, ~60 GB of RAM)::

    /workspace/project/praxis-1-oss/.venv/bin/python -m cobotmagic_deployment.tools.merge_praxis_lora \
        --base /workspace/dataset/checkpoints/praxis-1-yam \
        --adapter /workspace/dataset/checkpoints/praxis-1-yam_lora_vifailback_step001280 \
        --out /workspace/dataset/checkpoints/praxis-1-yam_vifailback_step001280_merged
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import yaml


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def lora_settings(adapter: Path, rank: int | None, alpha: float | None) -> tuple[int, float]:
    """Rank and alpha of the adapter: the training YAML, then COPY_MANIFEST.json."""
    found: dict[str, float] = {}
    for cfg in sorted(adapter.glob("*.yaml")):
        lora = (yaml.safe_load(cfg.read_text()) or {}).get("lora") or {}
        if "rank" in lora and "alpha" in lora:
            found = {"rank": lora["rank"], "alpha": lora["alpha"]}
            break
    manifest = adapter / "COPY_MANIFEST.json"
    if not found and manifest.exists():
        found = json.loads(manifest.read_text()).get("lora") or {}
    rank = int(rank if rank is not None else found.get("rank", 0))
    alpha = float(alpha if alpha is not None else found.get("alpha", 0.0))
    if rank <= 0 or alpha <= 0:
        raise SystemExit("LoRA rank/alpha not found; pass --rank and --alpha")
    return rank, alpha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="base praxis checkpoint directory")
    parser.add_argument("--adapter", type=Path, required=True, help="directory with trainable.safetensors")
    parser.add_argument("--out", type=Path, required=True, help="new checkpoint directory (must not exist)")
    parser.add_argument("--rank", type=int, help="override the LoRA rank")
    parser.add_argument("--alpha", type=float, help="override the LoRA alpha")
    parser.add_argument("--skip-base-checksums", action="store_true",
                        help="do not verify the base SHA256SUMS first (saves a few minutes)")
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from praxis.checkpoint import (load_config, save_checkpoint, validate_config,
                                   verify_checksums, weight_map)
    from praxis.train.lora import merged_state_dict

    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    trainable = args.adapter / "trainable.safetensors"
    rank, alpha = lora_settings(args.adapter, args.rank, args.alpha)
    scale = alpha / rank
    config = load_config(args.base)
    merged_config = args.adapter / "merged_model_config.json"
    if merged_config.exists():
        # The trainer saves model/ with the config of the policy it trained.
        config = json.loads(merged_config.read_text())
    validate_config(config)

    started = time.monotonic()
    if not args.skip_base_checksums:
        print(f"verifying {args.base}/SHA256SUMS ...", flush=True)
        verify_checksums(args.base)

    with safe_open(str(trainable), "pt", device="cpu") as handle:
        adapter = {key: handle.get_tensor(key) for key in handle.keys()}
    modules = sorted({key.rsplit(".", 1)[0] for key in adapter if key.endswith((".lora_a", ".lora_b"))})
    extra = sorted(key for key in adapter if not key.endswith((".lora_a", ".lora_b")))
    for module in modules:
        if f"{module}.lora_a" not in adapter or f"{module}.lora_b" not in adapter:
            raise SystemExit(f"incomplete adapter pair for {module}")
    print(f"adapter: {len(modules)} LoRA modules, {len(extra)} full tensors, rank={rank} alpha={alpha} "
          f"scale={scale}", flush=True)

    print(f"loading {args.base} ...", flush=True)
    shards = sorted(set(weight_map(args.base).values()))
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        with safe_open(str(args.base / shard), "pt", device="cpu") as handle:
            for key in handle.keys():
                state[key] = handle.get_tensor(key)

    # The layout merged_state_dict expects: the state dict of a policy after
    # apply_lora (<m>.base.weight, <m>.lora_a, <m>.lora_b).
    for module in modules:
        weight = state.pop(f"{module}.weight", None)
        if weight is None:
            raise SystemExit(f"adapter module {module} has no base weight")
        a, b = adapter[f"{module}.lora_a"], adapter[f"{module}.lora_b"]
        if a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank):
            raise SystemExit(f"{module}: adapter shapes {tuple(a.shape)}/{tuple(b.shape)} "
                             f"do not fit weight {tuple(weight.shape)} at rank {rank}")
        state[f"{module}.base.weight"] = weight
        if f"{module}.bias" in state:
            state[f"{module}.base.bias"] = state.pop(f"{module}.bias")
        state[f"{module}.lora_a"], state[f"{module}.lora_b"] = a, b
    for key in extra:  # lora.train_also tensors replace the base tensors
        if key not in state or state[key].shape != adapter[key].shape or state[key].dtype != adapter[key].dtype:
            raise SystemExit(f"full tensor {key} does not match the base checkpoint")
        state[key] = adapter[key]
    merged = merged_state_dict(state, {module: scale for module in modules})
    del state

    print(f"writing {args.out} ...", flush=True)
    save_checkpoint(args.out, merged, config)
    manifest = {
        "made_by": "cobotmagic_deployment/tools/merge_praxis_lora.py",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base": str(args.base.resolve()),
        "adapter": str(trainable.resolve()),
        "adapter_sha256": file_sha256(trainable),
        "lora": {"rank": rank, "alpha": alpha, "scale": scale, "modules": len(modules),
                 "full_tensors": extra},
        "method": "praxis.train.lora.merged_state_dict (fp32 add, rounded to the weight dtype)",
    }
    (args.out / "MERGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "seconds": round(time.monotonic() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
