"""Synthetic short-frame cardiac PET data with known cardiac and respiratory motion.

A 2-D short-axis-like phantom (left-ventricular ring, blood pool, liver, body)
is rendered for every 50-ms frame. The ring contracts with the cardiac cycle
and the heart and liver move with respiration; Poisson noise is added. Because
the R-wave times are known, PET-derived triggers can be checked against the
truth as well as against a simulated ECG recording.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from petgate.io import Dataset
from petgate.triggers import SMOOTH_FWHM_MM

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    description: str
    seed: int
    duration_s: float = 75.0
    frame_duration_s: float = 0.05
    size_px: int = 40
    voxel_mm: float = 5.0
    heart_rate_start: float = 66.0  # beats/min
    heart_rate_end: float = 66.0
    heart_rate_tau_s: float = 20.0  # time constant of the start-to-end change
    rr_jitter: float = 0.03  # fractional beat-to-beat variability
    resp_rate: float = 13.0  # breaths/min
    resp_jitter: float = 0.08
    resp_amplitude_px: float = 1.6
    peak_counts: float = 30.0  # expected counts per myocardial voxel per frame
    ecg_quality: str = "acceptable"
    ecg_jitter_s: float = 0.004
    ecg_keep_fraction: float = 1.0  # fraction of R waves the recording keeps
    ecg_burst_beats: float = 1.0  # mean length of runs of kept or lost beats
    ecg_spurious: int = 0  # false triggers added
    ecg_accept_window_s: tuple[float, float] = (0.75, 1.10)  # accepted cycle durations


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario(
            name="rest_clean_ecg",
            title="Rest, clean ECG",
            description=(
                "Steady rhythm near 66 beats/min, quiet breathing, good counts. "
                "The ECG recording keeps every R wave."
            ),
            seed=20261201,
        ),
        Scenario(
            name="stress_poor_ecg",
            title="Stress, poor ECG",
            description=(
                "Heart rate falling from 104 to 88 beats/min, deeper and faster breathing, "
                "half the counts. The ECG recording loses runs of R waves and adds false triggers."
            ),
            seed=20261202,
            heart_rate_start=104.0,
            heart_rate_end=88.0,
            rr_jitter=0.045,
            resp_rate=17.0,
            resp_jitter=0.12,
            resp_amplitude_px=2.2,
            peak_counts=15.0,
            ecg_quality="poor",
            ecg_jitter_s=0.010,
            ecg_keep_fraction=0.35,
            ecg_burst_beats=6.0,
            ecg_spurious=6,
            ecg_accept_window_s=(0.50, 0.80),
        ),
    )
}


def _event_times(
    rng: np.random.Generator, duration: float, period: Callable[[float], float], jitter: float
) -> FloatArray:
    """Event times from -2 periods to past the end; ``period(t)`` gives the local period."""
    t = -2.0 * period(0.0)
    out: list[float] = []
    while t < duration + 2.0 * period(duration):
        out.append(t)
        t += period(t) * max(0.5, 1.0 + jitter * rng.standard_normal())
    return np.asarray(out)


def _phase(t: FloatArray, events: FloatArray) -> FloatArray:
    k = np.searchsorted(events, t, side="right") - 1
    return (t - events[k]) / (events[k + 1] - events[k])


def contraction(phase: FloatArray) -> FloatArray:
    """Fractional contraction (0 at end-diastole, 1 at end-systole) versus cardiac phase.

    A raised cosine over the whole cycle. A waveform richer in harmonics puts
    its second harmonic inside the 1.0-3.5 Hz cardiac band at resting rates,
    and the extrema rule then counts extra beats (see the README).
    """
    return np.asarray(np.sin(np.pi * phase) ** 2, dtype=np.float64)


def _render(s: Scenario, contraction_t: FloatArray, resp_t: FloatArray) -> FloatArray:
    """Noise-free expected counts, shape (frames, size, size)."""
    n, up = s.size_px, 4
    c = (np.arange(n * up) + 0.5) / up - 0.5  # supersampled pixel-centre coordinates
    yy, xx = np.meshgrid(c, c, indexing="ij")
    body = (((xx - 19.5) / 17.0) ** 2 + ((yy - 19.5) / 15.0) ** 2) <= 1.0
    out = np.empty((contraction_t.size, n, n))
    for i, (con, dy) in enumerate(zip(contraction_t, resp_t, strict=True)):
        cy, cx = 16.0 + dy, 22.0
        r = np.hypot(yy - cy, xx - cx)
        r_in, r_out = 4.6 * (1.0 - 0.38 * con), 7.4 * (1.0 - 0.10 * con)
        img = np.where(body, 0.10, 0.0)
        img = np.where(r <= r_out, 1.0, img)  # myocardium
        img = np.where(r <= r_in, 0.22, img)  # blood pool
        liver = (((xx - 12.0) / 8.5) ** 2 + ((yy - (29.0 + dy)) / 4.5) ** 2) <= 1.0
        img = np.where(liver & (r > r_out), 0.55, img)
        out[i] = img.reshape(n, up, n, up).mean(axis=(1, 3))
    out = ndimage.gaussian_filter(out, sigma=(0.0, 1.0, 1.0), mode="constant")
    scaled: FloatArray = out * (s.peak_counts / out.max())
    return scaled


def _record_ecg(s: Scenario, rng: np.random.Generator, r_waves: FloatArray) -> FloatArray:
    """Simulated ECG recording: jitter, runs of lost beats, and false triggers."""
    keep = np.ones(r_waves.size, dtype=bool)
    if s.ecg_keep_fraction < 1.0:
        # two-state Markov chain with the requested stationary keep fraction
        p_leave_lost = 1.0 / s.ecg_burst_beats
        p_leave_kept = p_leave_lost * (1 - s.ecg_keep_fraction) / s.ecg_keep_fraction
        state = True
        for i in range(r_waves.size):
            keep[i] = state
            if rng.random() < (p_leave_kept if state else p_leave_lost):
                state = not state
    times = r_waves[keep] + s.ecg_jitter_s * rng.standard_normal(int(keep.sum()))
    false = rng.uniform(0.0, s.duration_s, size=s.ecg_spurious)
    return np.sort(np.concatenate([times, false]))


def simulate(scenario: Scenario) -> Dataset:
    """Generate one dataset. The result is fully determined by ``scenario.seed``."""
    s = scenario
    rng = np.random.default_rng(s.seed)
    n_frames = round(s.duration_s / s.frame_duration_s)
    t: FloatArray = (np.arange(n_frames, dtype=np.float64) + 0.5) * s.frame_duration_s

    def rr(at: float) -> float:
        hr = s.heart_rate_end + (s.heart_rate_start - s.heart_rate_end) * np.exp(
            -max(at, 0.0) / s.heart_rate_tau_s
        )
        return float(60.0 / hr)

    r_waves = _event_times(rng, s.duration_s, rr, s.rr_jitter)
    breaths = _event_times(rng, s.duration_s, lambda _: 60.0 / s.resp_rate, s.resp_jitter)
    # respiratory displacement: 0 at end-expiration, peak at end-inspiration (phase 0.4)
    resp_phase = _phase(t, breaths)
    resp = s.resp_amplitude_px * np.where(
        resp_phase < 0.4,
        np.sin(0.5 * np.pi * resp_phase / 0.4) ** 2,
        np.cos(0.5 * np.pi * (resp_phase - 0.4) / 0.6) ** 2,
    )
    expected = _render(s, contraction(_phase(t, r_waves)), resp)
    frames = np.minimum(rng.poisson(expected), 255).astype(np.uint8)

    in_scan = (r_waves >= 0) & (r_waves <= s.duration_s)
    ecg = _record_ecg(s, rng, r_waves[in_scan])
    ecg = ecg[(ecg >= 0) & (ecg <= s.duration_s)]
    insp = breaths + 0.4 * np.diff(np.append(breaths, breaths[-1] + 60.0 / s.resp_rate))
    meta = {
        "name": s.name,
        "title": s.title,
        "description": s.description,
        "shape": list(frames.shape),
        "dtype": "uint8",
        "axes": ["time", "y", "x"],
        "frame_duration_s": s.frame_duration_s,
        "voxel_mm": s.voxel_mm,
        "ecg_quality": s.ecg_quality,
        "ecg_accept_window_s": list(s.ecg_accept_window_s),
        "smooth_fwhm_px": SMOOTH_FWHM_MM / s.voxel_mm,
        "ecg_triggers_s": np.round(ecg, 4).tolist(),
        "true_r_waves_s": np.round(r_waves[in_scan], 4).tolist(),
        "true_end_inspiration_s": np.round(insp[(insp >= 0) & (insp <= s.duration_s)], 4).tolist(),
        "scenario": asdict(s),
    }
    return Dataset(s.name, frames, meta)
