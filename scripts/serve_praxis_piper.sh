#!/usr/bin/env bash
# Praxis-1 ViFailback policy server (see cobotmagic_deployment/configs/config_praxis_piper.yaml).
# Extra arguments go to the server, e.g. --device cuda:1, --mock --startup-test.
set -euo pipefail
DEPLOY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PRAXIS_PYTHON="${PRAXIS_PYTHON:-/workspace/project/praxis-1-oss/.venv/bin/python}"
cd "$DEPLOY_ROOT"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PRAXIS_CACHE_DIR="${PRAXIS_CACHE_DIR:-/workspace/.cache/praxis}"
exec "$PRAXIS_PYTHON" -m cobotmagic_deployment.servers.policy_server_praxis_piper "$@"
