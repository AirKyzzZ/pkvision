"""Flip counting that survives frames with no usable skeleton.

The frozen counter (`rule_counters.count`) interpolates keypoint positions across missing frames, which
shortcuts the rotation made inside the gap. This one keeps only trusted frames, unwraps the torso angle
with the rotation rate measured around each gap, and bounds the counted phase by a maximum flight time.
Developed on 200 MTL-AQA dives (2026-11-30); thresholds are not tuned for parkour yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.pose.rule_counters import CONF_VALID, L_HIP, L_SH, R_HIP, R_SH, activity_window

TORSO = [L_SH, R_SH, L_HIP, R_HIP]
SCALE_BAND = (0.6, 1.6)
MAX_JUMP_DEG = 115.0
RATE_MEMORY = 3


@dataclass
class FlipCount:
    flip: float | None
    net_angle_deg: float | None
    window: tuple[int, int] | None
    trusted_frac: float


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def trusted_torso(kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame indices and torso angles of frames whose torso is confident, athlete-sized and not a one-frame flip."""
    valid = (kps[:, TORSO, 2] >= CONF_VALID).all(1)
    axis = kps[:, [L_SH, R_SH], :2].mean(1) - kps[:, [L_HIP, R_HIP], :2].mean(1)
    length = np.linalg.norm(axis, axis=1)
    if valid.sum() >= 5:
        scale = np.median(length[valid])
        valid &= (length > SCALE_BAND[0] * scale) & (length < SCALE_BAND[1] * scale)
    t = np.flatnonzero(valid)
    angle = np.degrees(np.arctan2(axis[t, 0], -axis[t, 1]))
    keep = np.ones(len(t), bool)
    for i in range(1, len(t) - 1):
        around, here = wrap(angle[i + 1] - angle[i - 1]), wrap(angle[i] - angle[i - 1])
        if abs(here - around / 2) > MAX_JUMP_DEG and abs(around) < MAX_JUMP_DEG:
            keep[i] = False
    return t[keep], angle[keep]


def unwrap_with_rate(t: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Unwrapped angle at frames t: each step takes the number of whole turns closest to the recent rotation rate."""
    out, rates = [float(angle[0])], []
    for i in range(1, len(t)):
        gap = t[i] - t[i - 1]
        raw = wrap(angle[i] - angle[i - 1])
        expected = (np.median(rates[-RATE_MEMORY:]) if rates else 0.0) * gap
        step = raw + 360.0 * round((expected - raw) / 360.0)
        out.append(out[-1] + step)
        rates.append(step / gap)
    return np.array(out)


def count_flips(kps: np.ndarray, fps: float, max_flight_s: float = 2.0) -> FlipCount:
    if kps.ndim != 3 or kps.shape[1:] != (17, 3):
        raise ValueError(f"expected (T, 17, 3), got {kps.shape}")
    t, angle = trusted_torso(kps)
    trusted = len(t) / len(kps) if len(kps) else 0.0
    if len(t) < 2:
        return FlipCount(None, None, None, trusted)
    full = np.interp(np.arange(len(kps)), t, unwrap_with_rate(t, angle))
    window = activity_window(full, np.zeros(len(kps)), fps)
    if window is None:
        return FlipCount(0.0, 0.0, None, trusted)
    start, end = window
    end = min(end, start + int(round(max_flight_s * fps)))
    net = float(np.median(full[max(end - 1, start):end + 1]) - np.median(full[start:start + 2]))
    return FlipCount(round(abs(net) / 360 * 2) / 2, net, (int(start), int(end)), trusted)
