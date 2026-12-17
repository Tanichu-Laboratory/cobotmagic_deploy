"""Replay logged EEF chunks through every bridge filter, with and without rpy unwrap.

For each filter the logged policy chunks (``received_left/right``) are
processed twice: legacy (angles as plain numbers) and with the EEF angle
columns unwrapped. The metric is the geodesic rotation angle between each
filtered target and the policy's own target (for interpolation: the nearest
source row). A filter that only smooths should stay at a few hundredths of a
radian; values near pi mean a ~180 degree flipped wrist target.

    PYTHONPATH=. /workspace/project/OpenWAM/.venv-piper/bin/python \
        scripts/replay_eef_angle_unwrap.py
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

from cobotmagic_deployment.common.action_processing import exponential_temporal_ensemble
from cobotmagic_deployment.common.chunk_pipeline import ChunkPipeline
from cobotmagic_deployment.common.command_shaper import CommandShaper
from cobotmagic_deployment.common.eef_angles import EEF_ANGLE_COLUMNS

CHUNK_FILTERS = {
    'action_chunk_lowpass': {'action_chunk_lowpass': {'enabled': True, 'cutoff_hz': 1.2}},
    'action_chunk_smoothing': {'action_chunk_smoothing': {'enabled': True}},
    'action_chunk_monotonic': {'action_chunk_monotonic': {'enabled': True}},
    'chunk_interpolation_linear': {'chunk_interpolation': {'enabled': True, 'mode': 'linear', 'factor': 2.0}},
    'chunk_interpolation_adaptive': {'chunk_interpolation': {
        'enabled': True, 'mode': 'adaptive_delta', 'max_factor': 4,
        'joint_threshold': [0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.01], 'initial_bridge_enabled': True}},
}


def rotations(rows):
    return Rotation.from_euler('xyz', np.asarray(rows, np.float64)[:, 3:6])


def row_error(out, ref):
    return (rotations(ref).inv() * rotations(out)).magnitude()


def nearest_error(out, source):
    a = rotations(out).as_matrix()      # (N, 3, 3)
    b = rotations(source).as_matrix()   # (T, 3, 3)
    trace = np.einsum('nij,tij->nt', a, b)
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)).min(axis=1)


def summary(errors):
    e = np.concatenate(errors) if errors else np.zeros(0)
    return {
        'rows': int(e.size),
        'p50_rad': float(np.percentile(e, 50)),
        'p99_rad': float(np.percentile(e, 99)),
        'max_rad': float(e.max()),
        'rows_over_0p5_rad': int(np.sum(e > 0.5)),
    }


def load_runs(log_dir):
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(log_dir, 'action_chunks_*'))):
        chunks = []
        for path in sorted(glob.glob(os.path.join(run_dir, 'request_*.npz'))):
            d = np.load(path, allow_pickle=True)
            if 'received_left' not in d or d['received_left'].shape[1] != 7:
                continue
            chunks.append({k: d[k].astype(np.float32) for k in (
                'received_left', 'received_right', 'request_current_left', 'request_current_right')})
        if chunks:
            runs.append(chunks)
    return runs


def replay_chunk_filters(runs):
    results = {}
    for name, cfg in CHUNK_FILTERS.items():
        results[name] = {}
        for label, cols in (('legacy', ()), ('unwrap', EEF_ANGLE_COLUMNS)):
            pipe = ChunkPipeline(cfg, rate_hz=5, angle_columns=cols)
            errors = []
            for chunks in runs:
                for c in chunks:
                    out = pipe.process(c['received_left'], c['received_right'], None,
                                       c['request_current_left'], c['request_current_right'],
                                       c['request_current_left'], c['request_current_right'])
                    for side in ('left', 'right'):
                        src = c[f'received_{side}']
                        if name.startswith('chunk_interpolation'):
                            skip = out.get('initial_bridge_added_steps', 0)
                            errors.append(nearest_error(out[side][skip:], src))
                        else:
                            errors.append(row_error(out[side], src))
            results[name][label] = summary(errors)
    return results


def replay_step_filters(runs, alpha=0.5):
    """Temporal ensemble over the second half of each chunk and an EMA along each run."""
    results = {'temporal_ensemble': {}, 'action_filter': {}}
    for label, cols in (('legacy', ()), ('unwrap', EEF_ANGLE_COLUMNS)):
        ens_err, ema_err = [], []
        for chunks in runs:
            for prev, cur in zip(chunks, chunks[1:]):
                horizon = prev['received_left'].shape[0]
                if cur['received_left'].shape[0] != horizon:
                    continue
                overlap = horizon // 2
                old = {'start_step': 0, 'request_id': 1,
                       'left': prev['received_left'], 'right': prev['received_right']}
                new = {'start_step': horizon - overlap, 'request_id': 2,
                       'left': cur['received_left'], 'right': cur['received_right']}
                for step in range(horizon - overlap, horizon):
                    left, right, _, _ = exponential_temporal_ensemble(
                        [old, new], step, 2, decay=0.7, max_candidate_age=None, angle_columns=cols)
                    i = step - new['start_step']
                    ens_err.append(row_error(left[None], cur['received_left'][i][None]))
                    ens_err.append(row_error(right[None], cur['received_right'][i][None]))
            shaper = CommandShaper({'action_filter': {'enabled': True, 'ema_alpha': alpha,
                                                      'deadband': [0.0] * 7}}, angle_columns=cols)
            command_l, command_r = chunks[0]['request_current_left'], chunks[0]['request_current_right']
            for c in chunks:
                meta = {'request_current_left': c['request_current_left'],
                        'request_current_right': c['request_current_right'], 'executed_steps': 1}
                for tl, tr in zip(c['received_left'], c['received_right']):
                    out = shaper.shape(tl, tr, command_l, command_r, command_l, command_r,
                                       command_l, command_r, meta)
                    # EMA lag shows up in both modes; the unwrap keeps it at lag size.
                    ema_err.append(row_error(out['target_left'][None], tl[None]))
                    ema_err.append(row_error(out['target_right'][None], tr[None]))
                    command_l, command_r = out['target_left'], out['target_right']
        results['temporal_ensemble'][label] = summary(ens_err)
        results['action_filter'][label] = summary(ema_err)
    results['assumptions'] = {'temporal_ensemble_overlap_steps': 'half of the chunk horizon',
                              'exp_decay': 0.7, 'ema_alpha': alpha}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--log-dir', default='logs/action_commands')
    parser.add_argument('--output', default='logs/openwam_tracking_diagnosis/eef_angle_unwrap_replay.json')
    args = parser.parse_args()
    runs = load_runs(args.log_dir)
    report = {
        'log_dir': args.log_dir,
        'runs': len(runs),
        'chunks': int(sum(len(r) for r in runs)),
        'metric': 'geodesic rotation error (rad) between filtered target and policy target',
        'chunk_filters': replay_chunk_filters(runs),
        'step_filters': replay_step_filters(runs),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"runs={report['runs']} chunks={report['chunks']} -> {args.output}")
    for group in ('chunk_filters', 'step_filters'):
        for name, res in report[group].items():
            if name == 'assumptions':
                continue
            print(f"{name:30s} legacy max={res['legacy']['max_rad']:.3f} >0.5rad={res['legacy']['rows_over_0p5_rad']:6d} | "
                  f"unwrap p99={res['unwrap']['p99_rad']:.4f} max={res['unwrap']['max_rad']:.3f} "
                  f">0.5rad={res['unwrap']['rows_over_0p5_rad']}")


if __name__ == '__main__':
    main()
