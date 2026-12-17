"""Continuous handling of EEF Euler angles for bridge filters (ROS independent).

In ``action_mode: eef_absolute`` each arm row is ``[x, y, z, roll, pitch,
yaw, gripper]`` with angles in ``(-pi, pi]``. Policies such as OpenWAM
output poses whose roll/yaw sit near +-pi, so consecutive targets often jump
between ``+3.14`` and ``-3.14`` although the rotation barely changes. Filters
that average, interpolate or difference these values as plain numbers would
produce a target rotated by about 180 degrees.

The helpers here make the angle columns continuous before such arithmetic and
wrap them back afterwards:

* :func:`unwrap_chunk` removes 2*pi jumps along a chunk's time axis and moves
  the whole chunk onto the 2*pi branch nearest a reference pose.
* :func:`align_angles` shifts a pose by whole turns so each angle lies
  within pi of a reference (for blending / differencing two poses).
* :func:`angle_delta` is ``target - reference`` with angle deltas in
  ``[-pi, pi)``.
* :func:`wrap_angles` maps only out-of-range angles back to ``[-pi, pi)``, so
  values that were never shifted stay bit-identical.

``columns`` is ``()`` outside EEF mode, which turns every helper into a plain
copy / subtraction.
"""

import numpy as np

EEF_ANGLE_COLUMNS = (3, 4, 5)
TWO_PI = 2.0 * np.pi
# float32(pi) is 8.7e-8 above np.pi; treat such rounding as in range so that
# canonical policy outputs are never flipped to the opposite sign.
WRAP_TOLERANCE = 1e-6


def angle_columns_for_action_mode(action_mode):
    """Angle columns of an action row: roll/pitch/yaw in EEF mode, none for joints."""
    return EEF_ANGLE_COLUMNS if str(action_mode).lower() == 'eef_absolute' else ()


def _columns(columns, width):
    cols = [int(c) for c in columns]
    for c in cols:
        if not 0 <= c < width:
            raise ValueError(f"angle column {c} is outside an action row of width {width}")
    return cols


def wrap_angles(values, columns):
    """Copy of ``values`` with angle columns outside ``[-pi, pi]`` wrapped into ``[-pi, pi)``.

    Angles within ``WRAP_TOLERANCE`` of ``[-pi, pi]`` are returned unchanged.
    """
    out = np.array(values, dtype=np.float32, copy=True)
    if not columns or out.size == 0:
        return out
    cols = _columns(columns, out.shape[-1])
    angles = out[..., cols].astype(np.float64)
    wrapped = np.mod(angles + np.pi, TWO_PI) - np.pi
    out[..., cols] = np.where(np.abs(angles) > np.pi + WRAP_TOLERANCE, wrapped, angles).astype(np.float32)
    return out


def align_angles(values, reference, columns):
    """Shift angle columns of ``values`` by whole turns to lie within pi of ``reference``.

    ``values`` may be one pose ``(W,)`` or a chunk ``(T, W)``; ``reference``
    is one pose ``(W,)`` or an array broadcastable to ``values``. Non-angle
    columns are returned unchanged.
    """
    out = np.array(values, dtype=np.float32, copy=True)
    if not columns or out.size == 0 or reference is None:
        return out
    cols = _columns(columns, out.shape[-1])
    ref = np.asarray(reference, dtype=np.float64)[..., cols]
    angles = out[..., cols].astype(np.float64)
    turns = np.round((ref - angles) / TWO_PI)
    out[..., cols] = np.where(turns != 0.0, angles + turns * TWO_PI, angles).astype(np.float32)
    return out


def unwrap_chunk(mat, reference, columns):
    """Make a chunk's angle columns continuous in time, anchored near ``reference``.

    Consecutive rows never differ by more than pi in an angle column, and the
    first row lies within pi of ``reference`` (when given), so the chunk also
    continues smoothly from the current command.
    """
    out = np.array(mat, dtype=np.float32, copy=True)
    if not columns or out.ndim != 2 or out.shape[0] == 0:
        return out
    cols = _columns(columns, out.shape[1])
    angles = out[:, cols].astype(np.float64)
    unwrapped = np.unwrap(angles, axis=0)
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)[cols]
        unwrapped += np.round((ref - unwrapped[0]) / TWO_PI) * TWO_PI
    changed = np.abs(unwrapped - angles) > 1e-9
    out[:, cols] = np.where(changed, unwrapped, angles).astype(np.float32)
    return out


def angle_delta(target, reference, columns):
    """``target - reference`` with angle columns taken as the shortest turn."""
    target = np.asarray(target, dtype=np.float32)
    return target - align_angles(reference, target, columns)
