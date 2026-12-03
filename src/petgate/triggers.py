"""Trigger extraction from a series of short reconstructed PET frames.

Every step is a small pure function so that the JavaScript implementation in
``web/js/pipeline.js`` can mirror it line for line. The steps follow the MATLAB
pipeline used for the paper (see ``docs/original-pipeline.md``): Gaussian
smoothing of every frame, a tICV voxel screen computed from every fourth frame,
tICV-weighted PCA without mean-centring, selection of components by dominant
frequency, band-pass filtering, and location of alternating minima and maxima.
Two details that the available MATLAB code does not settle are fixed here and
listed in the README: the component taken when several fall in a band (the
first after the mean-dominated leading component, in order of decreasing
eigenvalue) and the band-pass filter (ideal, FFT-domain).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import fft, ndimage

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.intp]

CARDIAC_BAND_HZ: tuple[float, float] = (1.0, 3.5)
RESPIRATORY_BAND_HZ: tuple[float, float] = (0.1, 0.6)
Z_WINDOW: tuple[float, float] = (0.842, 2.326)  # standard normal 80th and 99th percentiles
N_COMPONENTS = 15
MASK_MARGIN_PX = 5
SMOOTH_FWHM_MM = 12.0
TICV_FRAME_STEP = 4  # tICV is estimated from every fourth frame
FIRST_COMPONENT = 1  # 0-based; component 0 of the uncentred PCA carries the mean image
MIN_EXTREMUM_DISTANCE = 5  # frames; like-signed extrema closer than this are merged
FWHM_PER_SIGMA = 2.35  # as in the MATLAB code (the exact value is 2.3548)


def smooth_frames(frames: NDArray[np.generic], fwhm_px: float | tuple[float, ...]) -> FloatArray:
    """Gaussian-smooth every frame in space (not in time).

    ``fwhm_px`` is the full width at half maximum in voxels, one value or one
    per spatial axis. Edges are replicated and the kernel is truncated at
    ceil(2 sigma) voxels, which matches MATLAB's ``imgaussfilt3`` defaults.
    """
    out = np.asarray(frames, dtype=np.float64)
    n_spatial = out.ndim - 1
    widths = (fwhm_px,) * n_spatial if isinstance(fwhm_px, int | float) else tuple(fwhm_px)
    if len(widths) != n_spatial:
        raise ValueError(f"expected {n_spatial} smoothing widths, got {len(widths)}")
    for axis, width in enumerate(widths, start=1):
        sigma = width / FWHM_PER_SIGMA
        if sigma > 0:
            out = ndimage.gaussian_filter1d(
                out, sigma, axis=axis, mode="nearest", radius=math.ceil(2 * sigma)
            )
    return out


def ticv_map(frames: NDArray[np.generic], frame_step: int = TICV_FRAME_STEP) -> FloatArray:
    """Temporal inverse coefficient of variation, mean / SD over time, per voxel.

    ``frames`` has time on axis 0; every ``frame_step``-th frame is used.
    Voxels with zero temporal SD get tICV = 0.
    """
    x = np.asarray(frames, dtype=np.float64)[::frame_step]
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    out = np.zeros_like(mu)
    np.divide(mu, sd, out=out, where=sd > 0)
    return out


def circular_mask(shape: tuple[int, ...], margin_px: int = MASK_MARGIN_PX) -> BoolArray:
    """Circular transaxial mask, ``margin_px`` smaller in radius than the field of view.

    The circle is defined on the last two axes and repeated over any leading
    (slice) axis.
    """
    ny, nx = shape[-2], shape[-1]
    radius = min(ny, nx) / 2 - margin_px
    yy, xx = np.ogrid[:ny, :nx]
    inside = (yy - (ny - 1) / 2) ** 2 + (xx - (nx - 1) / 2) ** 2 <= radius**2
    return np.broadcast_to(inside, shape).copy()


def select_voxels(
    ticv: FloatArray, mask: BoolArray, z_window: tuple[float, float] = Z_WINDOW
) -> BoolArray:
    """Voxels with mean + z_lo*SD < tICV <= mean + z_hi*SD.

    The mean and SD are taken over the non-zero tICV values inside the mask.
    """
    inside = mask & (ticv != 0)
    values = ticv[inside]
    m, s = values.mean(), values.std(ddof=1)
    lo, hi = m + z_window[0] * s, m + z_window[1] * s
    selected: BoolArray = inside & (ticv > lo) & (ticv <= hi)
    return selected


def pca_scores(
    time_courses: FloatArray, n_components: int = N_COMPONENTS
) -> tuple[FloatArray, FloatArray]:
    """Temporal principal components of a (time, voxel) matrix, without mean-centring.

    Returns ``(scores, eigenvalues)``: scores has shape (time, k) with
    components in order of decreasing eigenvalue of X X^T. Because the data
    are not centred, the first component is dominated by the mean image. Each
    component's sign is fixed so that its largest-magnitude voxel loading is
    positive, which makes the result reproducible across linear-algebra
    libraries.
    """
    u, s, vt = np.linalg.svd(time_courses, full_matrices=False)
    k = min(n_components, s.size)
    u, s, vt = u[:, :k], s[:k], vt[:k]
    pivot = np.abs(vt).argmax(axis=1)
    signs = np.sign(vt[np.arange(k), pivot])
    signs[signs == 0] = 1.0
    scores = u * s * signs
    return scores, s**2


def periodogram(y: FloatArray, fs: float) -> tuple[FloatArray, FloatArray]:
    """One-sided periodogram |FFT|^2 and its frequency axis (Hz)."""
    spec = np.abs(fft.rfft(y - y.mean())) ** 2
    return fft.rfftfreq(y.size, d=1 / fs), spec


def dominant_frequency(y: FloatArray, fs: float) -> float:
    """Frequency (Hz, > 0) at which the periodogram is largest."""
    freqs, spec = periodogram(y, fs)
    return float(freqs[1:][spec[1:].argmax()])


def band_bins(n: int, fs: float, band: tuple[float, float]) -> tuple[int, int]:
    """First and last FFT bin inside the band (inclusive), robust to rounding at the edges."""
    return math.ceil(band[0] * n / fs - 1e-9), math.floor(band[1] * n / fs + 1e-9)


def bandpass(y: FloatArray, fs: float, band: tuple[float, float]) -> FloatArray:
    """Ideal band-pass: keep FFT bins with band[0] <= f <= band[1], zero the rest."""
    spec = fft.rfft(y)
    k_lo, k_hi = band_bins(y.size, fs, band)
    spec[:k_lo] = 0
    spec[k_hi + 1 :] = 0
    return np.asarray(fft.irfft(spec, n=y.size), dtype=np.float64)


def _peaks(y: FloatArray, min_distance: int) -> IntArray:
    """Indices of local maxima more than ``min_distance`` samples apart.

    A flat-topped peak is reported at its first sample, and the two ends of
    the signal are never peaks. Peaks are then visited from the tallest down
    and every lower peak within ``min_distance`` samples of a kept peak is
    dropped, as MATLAB's ``findpeaks(..., 'MinPeakDistance', d)`` does.
    """
    found: list[int] = []
    n = y.size
    i = 1
    while i < n - 1:
        if y[i] > y[i - 1]:
            j = i
            while j < n - 1 and y[j + 1] == y[j]:
                j += 1
            if j < n - 1 and y[j + 1] < y[j]:
                found.append(i)
            i = j + 1
        else:
            i += 1
    idx = np.asarray(found, dtype=np.intp)
    keep = np.ones(idx.size, dtype=bool)
    for k in np.argsort(-y[idx], kind="stable"):
        if keep[k]:
            near = np.abs(idx - idx[k]) <= min_distance
            near[k] = False
            keep[near] = False
    return idx[keep]


def find_extrema(
    y: FloatArray, min_distance: int = MIN_EXTREMUM_DISTANCE
) -> tuple[IntArray, IntArray]:
    """Frame indices of alternating minima and maxima: min, max, min, max, ...

    Returns ``(minima, maxima)`` with ``minima[j] < maxima[j] < minima[j + 1]``
    for every j for which those elements exist.
    """
    maxima = _peaks(y, min_distance).tolist()
    minima = _peaks(-y, min_distance).tolist()
    j = 0
    while j < min(len(maxima), len(minima)):  # each maximum must follow its minimum
        if maxima[j] < minima[j]:
            del maxima[j]
        else:
            j += 1
    j = 0
    while j < min(len(maxima), len(minima)) - 1:  # one minimum between successive maxima
        if maxima[j] > minima[j + 1]:
            del minima[j + 1]
        else:
            j += 1
    return np.asarray(minima, dtype=np.intp), np.asarray(maxima, dtype=np.intp)


def frame_time(index: IntArray, fs: float) -> FloatArray:
    """Time (s) of the centre of each frame."""
    return (np.asarray(index, dtype=np.float64) + 0.5) / fs


@dataclass(frozen=True)
class SignalResult:
    """One extracted physiological signal."""

    component: int  # index of the selected principal component (0-based)
    dominant_hz: float
    signal: FloatArray  # band-passed component, one value per frame
    minima: IntArray  # frame indices, alternating with maxima
    maxima: IntArray
    triggers_s: FloatArray  # times of the maxima (frame centres)


@dataclass(frozen=True)
class PipelineResult:
    """Everything the pipeline computed, for inspection and plotting."""

    fs: float
    ticv: FloatArray
    mask: BoolArray
    selected: BoolArray
    scores: FloatArray
    explained_variance: FloatArray
    dominant_hz: FloatArray  # per component
    cardiac: SignalResult | None
    respiratory: SignalResult | None


def _extract(
    scores: FloatArray,
    dominant: FloatArray,
    fs: float,
    band: tuple[float, float],
    min_distance: int,
    first: int,
) -> SignalResult | None:
    ok = (dominant >= band[0] - 1e-9) & (dominant <= band[1] + 1e-9)
    ok[:first] = False
    in_band = np.flatnonzero(ok)
    if in_band.size == 0:
        return None
    k = int(in_band[0])
    signal = bandpass(scores[:, k], fs, band)
    minima, maxima = find_extrema(signal, min_distance)
    return SignalResult(k, float(dominant[k]), signal, minima, maxima, frame_time(maxima, fs))


def extract_triggers(
    frames: NDArray[np.generic],
    frame_duration_s: float,
    *,
    smooth_fwhm_px: float | tuple[float, ...] = 0.0,
    z_window: tuple[float, float] = Z_WINDOW,
    n_components: int = N_COMPONENTS,
    cardiac_band_hz: tuple[float, float] = CARDIAC_BAND_HZ,
    respiratory_band_hz: tuple[float, float] = RESPIRATORY_BAND_HZ,
    mask_margin_px: int = MASK_MARGIN_PX,
    min_extremum_distance: int = MIN_EXTREMUM_DISTANCE,
    first_component: int = FIRST_COMPONENT,
) -> PipelineResult:
    """Run the full pipeline on frames with time on axis 0.

    ``smooth_fwhm_px`` is the Gaussian smoothing width in voxels; the paper
    used 12 mm (``SMOOTH_FWHM_MM`` divided by the voxel size). Components
    before ``first_component`` are not candidates. ``cardiac`` or
    ``respiratory`` is ``None`` when no candidate among the first
    ``n_components`` has its dominant frequency in that band.
    """
    fs = 1.0 / frame_duration_s
    smoothed = smooth_frames(frames, smooth_fwhm_px)
    ticv = ticv_map(smoothed)
    mask = circular_mask(ticv.shape, mask_margin_px)
    selected = select_voxels(ticv, mask, z_window)
    if selected.sum() < 2:
        raise ValueError("fewer than two voxels passed the tICV window")
    x = smoothed[:, selected] * ticv[selected]
    scores, eigenvalues = pca_scores(x, n_components)
    dominant = np.array([dominant_frequency(scores[:, k], fs) for k in range(scores.shape[1])])
    return PipelineResult(
        fs=fs,
        ticv=ticv,
        mask=mask,
        selected=selected,
        scores=scores,
        explained_variance=eigenvalues,
        dominant_hz=dominant,
        cardiac=_extract(
            scores, dominant, fs, cardiac_band_hz, min_extremum_distance, first_component
        ),
        respiratory=_extract(
            scores, dominant, fs, respiratory_band_hz, min_extremum_distance, first_component
        ),
    )
