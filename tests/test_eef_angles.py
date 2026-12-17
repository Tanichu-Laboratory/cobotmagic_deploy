"""EEF roll/pitch/yaw unwrap across every bridge filter (no ROS required).

Each test feeds EEF rows whose roll/yaw cross +-pi. Without unwrap the
filters averaged +3.14 and -3.14 into ~0, i.e. a target flipped by ~180 deg.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobotmagic_deployment.common.action_processing import exponential_temporal_ensemble
from cobotmagic_deployment.common.chunk_pipeline import ChunkPipeline
from cobotmagic_deployment.common.chunk_scheduler import ChunkScheduler
from cobotmagic_deployment.common.command_shaper import CommandShaper
from cobotmagic_deployment.common.eef_angles import (
    EEF_ANGLE_COLUMNS, align_angles, angle_columns_for_action_mode, angle_delta, unwrap_chunk, wrap_angles,
)

PI = np.pi
COLS = EEF_ANGLE_COLUMNS


def wrap(x):
    return (np.asarray(x, np.float64) + PI) % (2 * PI) - PI


def pose(roll, pitch=0.3, yaw=-PI + 0.02, xyz=(0.3, 0.0, 0.2), grip=0.05):
    return np.array([*xyz, wrap(roll), pitch, wrap(yaw), grip], np.float32)


def crossing_chunk(T=32, start=PI - 0.08, rate=0.005):
    """Roll rises through +pi and yaw falls through -pi; xyz ramps linearly."""
    t = np.arange(T, dtype=np.float64)
    rows = np.zeros((T, 7), np.float32)
    rows[:, 0] = 0.3 + 0.002 * t
    rows[:, 1] = -0.05 + 0.001 * t
    rows[:, 2] = 0.2
    rows[:, 3] = wrap(start + rate * t)
    rows[:, 4] = 0.3 + 0.002 * t
    rows[:, 5] = wrap(-PI + 0.06 - rate * t)
    rows[:, 6] = 0.05
    return rows


def rot_error(a, b):
    """Geodesic angle (rad) between the EEF rotations of rows ``a`` and ``b``."""
    ra = Rotation.from_euler('xyz', np.atleast_2d(a)[:, 3:6].astype(np.float64))
    rb = Rotation.from_euler('xyz', np.atleast_2d(b)[:, 3:6].astype(np.float64))
    return (ra.inv() * rb).magnitude()


def assert_canonical(mat):
    angles = np.atleast_2d(mat)[:, 3:6]
    assert np.all(angles >= -PI - 1e-6) and np.all(angles <= PI + 1e-6)


# --- helpers -------------------------------------------------------------------

def test_helpers_unwrap_align_wrap_and_delta():
    assert angle_columns_for_action_mode('eef_absolute') == COLS
    assert angle_columns_for_action_mode('absolute') == ()
    c = crossing_chunk()
    u = unwrap_chunk(c, c[0], COLS)
    assert np.max(np.abs(np.diff(u[:, 3:6], axis=0))) < 0.01
    np.testing.assert_array_equal(u[0], c[0])  # anchored on the reference branch
    back = wrap_angles(u, COLS)
    assert_canonical(back)
    np.testing.assert_allclose(angle_delta(back, c, COLS), 0.0, atol=1e-6)  # +pi == -pi
    # Anchoring to a reference on the other side of +-pi shifts the whole chunk.
    ref = pose(-PI + 0.01, yaw=PI - 0.01)
    shifted = unwrap_chunk(c, ref, COLS)
    assert shifted[0, 3] < -PI and shifted[0, 5] > PI
    assert np.all(np.abs(angle_delta(shifted[0], ref, COLS)) < 0.2)
    a = align_angles(pose(-3.13), pose(3.13), COLS)
    assert a[3] == pytest.approx(2 * PI - 3.13, abs=1e-6)
    d = angle_delta(pose(-3.13), pose(3.13), COLS)
    assert d[3] == pytest.approx(2 * PI - 6.26, abs=1e-5) and d[0] == 0.0
    # Joint mode: plain arithmetic, values untouched.
    j = np.array([0, 0, 0, 3.5, 0, -4.0, 0], np.float32)
    np.testing.assert_array_equal(wrap_angles(j, ()), j)
    np.testing.assert_array_equal(unwrap_chunk(np.stack([j, -j]), j, ()), np.stack([j, -j]))


def test_wrap_leaves_in_range_values_bit_identical():
    c = crossing_chunk()
    np.testing.assert_array_equal(wrap_angles(c, COLS), c)
    np.testing.assert_array_equal(align_angles(c[5], c[5], COLS), c[5])


# --- chunk-level stages --------------------------------------------------------

CHUNK_STAGES = {
    'lowpass': {'action_chunk_lowpass': {'enabled': True, 'cutoff_hz': 1.2}},
    'smoothing': {'action_chunk_smoothing': {'enabled': True, 'upsample_factor': 2,
                                             'window_length': 21, 'polyorder': 3}},
    'monotonic': {'action_chunk_monotonic': {'enabled': True, 'strength': 1.0}},
    'linear_interp': {'chunk_interpolation': {'enabled': True, 'mode': 'linear', 'factor': 2.0}},
    'adaptive_interp': {'chunk_interpolation': {
        'enabled': True, 'mode': 'adaptive_delta', 'min_factor': 1, 'max_factor': 4,
        'joint_threshold': [0.01, 0.01, 0.01, 0.004, 0.004, 0.004, 0.01],
        'initial_bridge_enabled': True}},
}


@pytest.mark.parametrize('stage', sorted(CHUNK_STAGES))
@pytest.mark.parametrize('angle_columns, max_err', [(COLS, 0.01), ((), None)])
def test_chunk_stage_keeps_orientation_across_pi(stage, angle_columns, max_err):
    c = crossing_chunk()
    command = c[0].copy()
    pipe = ChunkPipeline(CHUNK_STAGES[stage], rate_hz=5, angle_columns=angle_columns)
    out = pipe.process(c, c.copy(), None, command, command, command, command)
    left = out['left']
    if stage in ('linear_interp', 'adaptive_interp'):
        # Upsampled rows must lie on the geodesic between neighbouring source rows.
        ref = Rotation.from_euler('xyz', np.unwrap(c[:, 3:6].astype(np.float64), axis=0))
        nearest = np.array([np.min((ref.inv() * Rotation.from_euler('xyz', r[3:6])).magnitude())
                            for r in left.astype(np.float64)])
        err = nearest
    else:
        err = rot_error(left, c)
    if max_err is None:
        # Legacy joint-style arithmetic (documents the bug this module fixes).
        assert np.max(err) > 0.1
        return
    assert np.max(err) < max_err, f'{stage}: max rotation error {np.max(err):.4f} rad'
    assert_canonical(left)
    for key in ('lowpass_left', 'monotonic_left'):
        assert_canonical(out[key])


def test_chunk_stage_from_command_on_other_branch():
    """Command at -pi+eps, chunk at +pi-eps: the bridge segment must take the short way."""
    c = crossing_chunk(start=PI - 0.03, rate=0.0)
    command = c[0].copy()
    command[3] = wrap(c[0, 3] + 0.05)  # -pi + 0.02: 0.05 rad away, across the cut
    cfg = CHUNK_STAGES['adaptive_interp']
    out = ChunkPipeline(cfg, rate_hz=5, angle_columns=COLS).process(
        c, c.copy(), None, command, command, command, command)
    assert out['initial_bridge_added_steps'] > 0
    bridge = out['left'][:out['initial_bridge_added_steps'] + 1]
    assert np.max(rot_error(bridge, np.repeat(command[None], len(bridge), 0))) <= 0.05 + 1e-4


def test_terminal_filter_compares_shortest_turn():
    c = np.repeat(pose(PI - 0.005)[None], 8, axis=0)  # roll  +3.1366
    initial = pose(-PI + 0.005)                        # roll  -3.1366: 0.01 rad away
    cfg = {'chunk_terminal_displacement_filter': {
        'enabled': True, 'left_threshold': [0.0, 0, 0, 0.05, 0, 0, 0], 'right_threshold': [0.0] * 7}}
    out = ChunkPipeline(cfg, rate_hz=5, angle_columns=COLS).process(
        c, c.copy(), None, c[0], c[0], initial, initial)
    assert out['terminal_cancel_left'][3]
    assert abs(out['terminal_delta_left'][3]) == pytest.approx(0.01, abs=1e-4)
    np.testing.assert_allclose(out['left'][:, 3], initial[3], atol=1e-6)
    legacy = ChunkPipeline(cfg, rate_hz=5).process(c, c.copy(), None, c[0], c[0], initial, initial)
    assert not legacy['terminal_cancel_left'][3]


def test_pipeline_without_angle_stages_is_bit_identical():
    c = crossing_chunk()
    cfg = {'open_loop_steps': 16, 'chunk_action_skip_steps': 1}
    out = ChunkPipeline(cfg, rate_hz=5, angle_columns=COLS).process(
        c, c.copy(), None, pose(-PI + 0.5), pose(-PI + 0.5), c[0], c[0])
    np.testing.assert_array_equal(out['left'], c)
    np.testing.assert_array_equal(out['lowpass_left'], c)


# --- step-level stages ---------------------------------------------------------

def test_temporal_ensemble_averages_on_one_branch():
    old = {'start_step': 0, 'request_id': 1,
           'left': np.repeat(pose(PI - 0.01)[None], 6, 0), 'right': np.repeat(pose(0.2)[None], 6, 0)}
    new = {'start_step': 2, 'request_id': 2,
           'left': np.repeat(pose(-PI + 0.01)[None], 6, 0), 'right': np.repeat(pose(0.4)[None], 6, 0)}
    left, right, count, _ = exponential_temporal_ensemble(
        [old, new], 3, 2, decay=0.0, max_candidate_age=None, angle_columns=COLS)
    assert count == 2
    assert abs(left[3]) == pytest.approx(PI, abs=1e-5)          # midpoint of +-(pi-0.01)
    assert right[3] == pytest.approx(0.3, abs=1e-6)            # normal angles unchanged
    assert rot_error(left, pose(PI))[0] < 1e-4
    legacy, _, _, _ = exponential_temporal_ensemble([old, new], 3, 2, decay=0.0, max_candidate_age=None)
    assert abs(legacy[3]) < 0.01  # ~180 deg flipped target

    sched = ChunkScheduler({'temporal_ensemble': {'enabled': True, 'exp_decay': 0.0}}, rate_hz=5,
                           angle_columns=COLS)
    for chunk in (old, new):
        chunk.update(executed_steps=0, overlap_steps=None, steps_to_execute=6)
        sched.add_chunk(chunk)
    sched.step = 3
    ens = sched.ensemble(new)
    assert ens is not None and abs(ens[0][3]) == pytest.approx(PI, abs=1e-5)


def shape_once(cfg, target, command, executed_steps=1, shaper=None):
    shaper = shaper or CommandShaper(cfg, angle_columns=COLS)
    c = {'request_current_left': command, 'request_current_right': command, 'executed_steps': executed_steps}
    return shaper, shaper.shape(target, target, command, command, command, command, command, command, c)


def test_ema_filter_blends_across_pi():
    cfg = {'action_filter': {'enabled': True, 'ema_alpha': 0.5, 'deadband': [0.0] * 7}}
    command, target = pose(PI - 0.02), pose(-PI + 0.02)
    shaper, out = shape_once(cfg, target, command)
    assert abs(out['filtered_left'][3]) == pytest.approx(PI, abs=1e-5)
    assert rot_error(out['target_left'], pose(PI))[0] < 1e-4
    assert_canonical(shaper.filtered_left)
    # Many steps toward the target converge to it without passing through 0.
    for _ in range(30):
        shaper, out = shape_once(cfg, target, command, shaper=shaper)
        assert abs(out['target_left'][3]) > PI - 0.03
    assert rot_error(out['target_left'], target)[0] < 1e-4


def test_ema_deadband_uses_shortest_turn():
    cfg = {'action_filter': {'enabled': True, 'ema_alpha': 1.0, 'deadband': [0, 0, 0, 0.05, 0, 0, 0]}}
    command, target = pose(PI - 0.01), pose(-PI + 0.01)
    _, out = shape_once(cfg, target, command)
    assert out['filtered_left'][3] == command[3]  # 0.02 rad < deadband: hold command


def test_delta_clip_uses_shortest_turn():
    cfg = {'delta_clip': {'enabled': True, 'reference': 'command', 'max_delta': [0.1] * 7}}
    command, target = pose(PI - 0.01), pose(-PI + 0.01)
    _, out = shape_once(cfg, target, command)
    np.testing.assert_allclose(out['target_left'][3], target[3], atol=1e-6)  # 0.02 rad: not clipped
    far = pose(PI - 0.3 + PI)  # 0.3 rad past the cut from command (0.29 rad)
    _, out = shape_once(cfg, far, command)
    step = angle_delta(out['target_left'], command, COLS)
    assert step[3] == pytest.approx(0.1, abs=1e-5)
    assert_canonical(out['target_left'])


def test_command_deadband_uses_shortest_turn():
    cfg = {'command_delta_deadband': {'enabled': True, 'left': [0, 0, 0, 0.03, 0, 0, 0], 'right': [0.0] * 7}}
    command, target = pose(PI - 0.005), pose(-PI + 0.005)
    _, out = shape_once(cfg, target, command)
    assert out['target_left'][3] == command[3]
    assert out['deadband_residual_left'][3] == pytest.approx(0.01, abs=1e-5)
    assert out['target_right'][3] == pytest.approx(target[3], abs=1e-6)  # right: no deadband


def test_first_action_delta_scale_uses_shortest_turn():
    cfg = {'first_action_delta_scale': {'enabled': True, 'coefficient': 0.5}}
    command, target = pose(PI - 0.04), pose(-PI + 0.04)
    _, out = shape_once(cfg, target, command, executed_steps=0)
    assert abs(out['target_left'][3]) == pytest.approx(PI, abs=1e-5)
    assert_canonical(out['target_left'])


def test_joint_mode_shaper_unchanged():
    cfg = {'delta_clip': {'enabled': True, 'reference': 'command', 'max_delta': [0.1] * 7}}
    shaper = CommandShaper(cfg)  # joint mode: no angle columns
    zero = np.zeros(7, np.float32)
    target = np.array([0, 0, 0, 3.0, 0, 0, 0], np.float32)
    c = {'request_current_left': zero, 'request_current_right': zero, 'executed_steps': 1}
    out = shaper.shape(target, target, zero, zero, zero, zero, zero, zero, c)
    assert out['target_left'][3] == pytest.approx(0.1)
