"""Contact program: a whole demonstration compiled into the shared 2.5D contact space (design v3 draft, Sec. 1).

Unlike the 32-step training chunks (`motion.encode_motion`, anchored at the chunk's first step), a program
covers the full episode, so a hand may be invisible at the start. Per hand:

    u = X / Z, v = Y / Z     in the episode's first camera frame (OpenCV; head motion removed for humans)
    rho = log(Z / Z_ref)     Z_ref = median depth of the hand's valid frames
    o in [0, 1]              openness (robot gripper value, human pinch aperture normalized by the audit p1/p99)

The trajectory is resampled to PROGRAM_STEPS over normalized time [0, 1], so human and robot speeds do not
matter. Grasp/release events are hysteresis crossings of the smoothed openness, relative to each hand's own range in
the episode (human pinch aperture rarely spans the global range: an object sits between the fingers), counted
only when that range is at least MIN_RANGE. Keyframes are the first frame, each event frame and the last frame;
an episode without events gets contact-point pauses (speed minima) instead, which mark grasp/release in both
domains.
"""

from __future__ import annotations

import numpy as np

from . import motion

PROGRAM_STEPS = 64
CLOSE_BELOW, OPEN_ABOVE = 0.35, 0.65  # hysteresis on smoothed openness
SMOOTH = 5  # median filter width (frames)
MIN_DWELL_S = 0.2  # a new state must hold this long to count as an event
MIN_RANGE = 0.15  # openness p5-p95 needed to detect events (~1.7 cm of human pinch aperture)
MAX_PAUSES = 4
SETTLE_S = 0.3  # ignore crossings this close to the start: the initial state is still settling
MAX_EVENTS = 8
EVENT_DIM = 6  # [t_norm, hand, closed(1)/opened(0), u, v, rho]


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=-1)


def encode_program_points(points: np.ndarray, openness: np.ndarray, valid: np.ndarray):
    """points (T, 2, 3) in the first camera frame, openness (T, 2), valid (T, 2) -> (T, 8) u,v,rho,o per hand, mask."""
    z = points[..., 2]
    valid = valid & (z > motion.MIN_DEPTH_M)
    out = np.zeros(points.shape[:2] + (4,), np.float32)
    for h in range(points.shape[1]):
        m = valid[:, h]
        if not m.any():
            continue
        zr = np.median(z[m, h])
        out[m, h, 0] = points[m, h, 0] / z[m, h]
        out[m, h, 1] = points[m, h, 1] / z[m, h]
        out[m, h, 2] = np.log(z[m, h] / zr)
        out[m, h, 3] = openness[m, h]
    return out.reshape(len(out), -1), np.repeat(valid[..., None], 4, -1).reshape(len(out), -1)


def detect_events(openness: np.ndarray, valid: np.ndarray, fps: float) -> list[tuple[int, int, int]]:
    """(frame, hand, closed) for each hysteresis crossing of the smoothed openness that holds MIN_DWELL_S."""
    dwell = max(1, int(round(MIN_DWELL_S * fps)))
    events = []
    for h in range(openness.shape[1]):
        o = openness[:, h].astype(np.float64)
        if valid[:, h].sum() < dwell:
            continue
        # carry the last valid value through invalid frames so occlusions do not create events
        idx = np.where(valid[:, h], np.arange(len(o)), 0)
        o = _median_filter(o[np.maximum.accumulate(idx)], SMOOTH)
        lo, hi = np.percentile(o[valid[:, h]], [5, 95])
        if hi - lo < MIN_RANGE:
            continue
        o = (o - lo) / (hi - lo)
        t0 = min(len(o) - 1, int(round(SETTLE_S * fps)))
        state = int(o[t0] < CLOSE_BELOW)  # the state once settled, so a settling transient is not an event
        for t in range(t0 + 1, len(o)):
            new = 1 if o[t] < CLOSE_BELOW else 0 if o[t] > OPEN_ABOVE else state
            if new != state and (o[t:t + dwell] < CLOSE_BELOW if new else o[t:t + dwell] > OPEN_ABOVE).all():
                events.append((t, h, new))
                state = new
    return sorted(events)[:MAX_EVENTS]


def detect_pauses(traj: np.ndarray, mask: np.ndarray, fps: float) -> list[int]:
    """Frames where the fastest valid contact point is at a local speed minimum (u, v, rho per second)."""
    pos = traj.reshape(len(traj), 2, 4)[..., :3]
    m = mask.reshape(len(traj), 2, 4)[..., 0]
    step = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * (m[1:] & m[:-1])
    speed = _median_filter(step.max(1) * fps, max(3, int(round(0.2 * fps)) | 1))
    w = max(1, int(round(0.5 * fps)))
    cand = [t for t in range(w, len(speed) - w)
            if speed[t] == speed[t - w:t + w + 1].min() and speed[t] < 0.5 * speed[t - w:t + w + 1].max()]
    return [c + 1 for c in sorted(cand, key=lambda t: speed[t])[:MAX_PAUSES]]


def compile_program(points: np.ndarray, openness: np.ndarray, valid: np.ndarray, fps: float) -> dict:
    """points (T, 2, 3) in the first camera frame; returns the program arrays plus keyframe indices."""
    traj, mask = encode_program_points(points, openness, valid)
    steps, smask = motion.resample_chunk(traj, mask, PROGRAM_STEPS)
    ev = detect_events(openness, valid, fps)
    events = np.zeros((MAX_EVENTS, EVENT_DIM), np.float32)
    ev_mask = np.zeros(MAX_EVENTS, bool)
    for i, (t, h, closed) in enumerate(ev):
        events[i] = [t / max(1, len(traj) - 1), h, closed, *traj[t, 4 * h:4 * h + 3]]
        ev_mask[i] = mask[t, 4 * h]
    inner = [t for t, _, _ in ev] or detect_pauses(traj, mask, fps)
    keyframes = sorted({0, len(traj) - 1, *inner})
    return {"traj": steps, "traj_mask": smask, "events": events, "event_mask": ev_mask,
            "keyframes": np.asarray(keyframes, np.int32), "n_frames": len(traj)}
