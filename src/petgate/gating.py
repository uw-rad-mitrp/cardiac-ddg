"""Gate boundaries from PET-derived extrema or ECG triggers, and gated averages.

Gate boundaries are arrays of shape (n_gates, n_cycles) in seconds, the layout
the list-mode reconstruction of the paper takes (there in milliseconds).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
BoolArray = NDArray[np.bool_]

RUNNING_MEAN_CYCLES = 6


@dataclass(frozen=True)
class Gates:
    """Start and stop time (s) of every gate of every cycle, shape (n_gates, n_cycles)."""

    start: FloatArray
    stop: FloatArray

    @property
    def n_gates(self) -> int:
        return int(self.start.shape[0])

    @property
    def n_cycles(self) -> int:
        return int(self.start.shape[1])

    @property
    def cycle_s(self) -> FloatArray:
        """Duration of each cycle: last gate's stop minus first gate's start."""
        return np.asarray(self.stop[-1] - self.start[0], dtype=np.float64)


def extrema_gates(minima_s: FloatArray, maxima_s: FloatArray, n_gates: int) -> Gates:
    """Gates of a PET-derived signal from its alternating minima and maxima.

    A cycle runs from just before one maximum to just before the next. With
    ``rise`` the time from a minimum to the following maximum and ``fall`` the
    time from that maximum to the next minimum, gate 0 spans the maximum from
    ``rise / n`` before it to ``fall / n`` after it, the next ``n/2 - 1`` gates
    divide the rest of the fall equally, gate ``n/2`` spans the minimum in the
    same way, and the remaining gates divide the rest of the next rise.

    ``minima_s[j] < maxima_s[j] < minima_s[j + 1]`` is required, as returned by
    :func:`petgate.triggers.find_extrema`. Cycle j uses minima j and j+1 and
    maxima j and j+1.
    """
    if n_gates < 4 or n_gates % 2:
        raise ValueError("n_gates must be even and at least 4")
    n_cycles = max(0, min(minima_s.size - 1, maxima_s.size) - 1)
    lo, hi = minima_s[:n_cycles], maxima_s[:n_cycles]
    lo_next, hi_next = minima_s[1 : n_cycles + 1], maxima_s[1 : n_cycles + 1]
    rise, fall, rise_next = hi - lo, lo_next - hi, hi_next - lo_next
    half = n_gates // 2
    edges = np.empty((n_gates + 1, n_cycles))
    edges[0] = hi - rise / n_gates
    for g in range(1, half + 1):  # after the maximum: ends of gates 0 .. half-1
        edges[g] = hi + fall * (2 * g - 1) / n_gates
    for g in range(1, half + 1):  # after the minimum: ends of gates half .. n-1
        edges[half + g] = lo_next + rise_next * (2 * g - 1) / n_gates
    return Gates(edges[:-1].copy(), edges[1:].copy())


def ecg_gates(
    triggers_s: FloatArray, n_gates: int, accept_window_s: tuple[float, float]
) -> tuple[Gates, BoolArray]:
    """Equal gates between successive ECG triggers, with cycle rejection.

    Every cycle is divided into ``n_gates`` equal gates, shifted earlier by
    half a gate of the first cycle so that gate 0 is centred on the R wave.
    Cycles shorter or longer than ``accept_window_s`` are rejected. Returns
    the gates of the accepted cycles and one boolean per detected cycle.
    """
    duration = np.diff(triggers_s)
    if duration.size == 0:
        empty = np.empty((n_gates, 0))
        return Gates(empty, empty.copy()), np.zeros(0, dtype=bool)
    accepted = (duration >= accept_window_s[0]) & (duration <= accept_window_s[1])
    width = duration[accepted] / n_gates
    shift = duration[0] / n_gates / 2
    start = triggers_s[:-1][accepted] - shift + np.arange(n_gates)[:, None] * width
    return Gates(start, start + width), accepted


def assign_frames(n_frames: int, frame_duration_s: float, gates: Gates) -> IntArray:
    """Gate index (0..n_gates-1) of each frame, by the time of its centre; -1 if ungated."""
    t = (np.arange(n_frames) + 0.5) * frame_duration_s
    out = np.full(n_frames, -1, dtype=np.intp)
    for g in range(gates.n_gates):
        for a, b in zip(gates.start[g], gates.stop[g], strict=True):
            out[(t >= a) & (t < b)] = g
    return out


@dataclass(frozen=True)
class GatedSeries:
    """Mean image per gate and the number of frames that went into each."""

    images: FloatArray  # (n_gates, ...) or (n_cardiac, n_respiratory, ...)
    frames_per_gate: IntArray
    fraction_used: float


def gated_mean(
    frames: NDArray[np.generic],
    cardiac_gates: IntArray,
    n_cardiac: int,
    respiratory_gates: IntArray | None = None,
    n_respiratory: int = 1,
) -> GatedSeries:
    """Average the frames in each cardiac gate, or each cardiac x respiratory bin."""
    x = np.asarray(frames, dtype=np.float64)
    resp = np.zeros_like(cardiac_gates) if respiratory_gates is None else respiratory_gates
    used = (cardiac_gates >= 0) & (resp >= 0)
    flat = cardiac_gates[used] * n_respiratory + resp[used]
    n_bins = n_cardiac * n_respiratory
    counts: IntArray = np.bincount(flat, minlength=n_bins)
    sums = np.zeros((n_bins, *x.shape[1:]))
    np.add.at(sums, flat, x[used])
    with np.errstate(invalid="ignore", divide="ignore"):
        images = sums / counts.reshape(-1, *([1] * (x.ndim - 1)))
    images = np.nan_to_num(images)
    if respiratory_gates is not None:
        images = images.reshape(n_cardiac, n_respiratory, *x.shape[1:])
        counts = counts.reshape(n_cardiac, n_respiratory)
    return GatedSeries(images, counts.astype(np.intp), float(used.mean()))


def cycle_rates(gates: Gates) -> FloatArray:
    """Rate of each gated cycle (per minute): 60 / cycle duration."""
    return np.asarray(60.0 / gates.cycle_s, dtype=np.float64)


def mean_rate_per_min(gates: Gates) -> float:
    """Scan-mean rate as in the paper: the mean of the per-cycle rates."""
    return float(cycle_rates(gates).mean()) if gates.n_cycles else float("nan")


def running_rate(
    gates: Gates, n_cycles: int = RUNNING_MEAN_CYCLES
) -> tuple[FloatArray, FloatArray]:
    """Running mean of the per-cycle rate over ``n_cycles`` cycles.

    Returns the mean mid-cycle time of each run and its mean rate. A run that
    spans a gap left by rejected cycles is NaN.
    """
    if gates.n_cycles < n_cycles:
        return np.empty(0), np.empty(0)
    mid = gates.start[0] + gates.cycle_s / 2
    kernel = np.ones(n_cycles) / n_cycles
    t = np.convolve(mid, kernel, mode="valid")
    rate = np.convolve(cycle_rates(gates), kernel, mode="valid")
    contiguous = np.diff(gates.start[0]) <= 1.5 * gates.cycle_s[:-1]
    gaps = np.convolve(~contiguous, np.ones(n_cycles - 1), mode="valid") > 0
    rate[gaps] = np.nan
    return t, rate
