import numpy as np
import pytest

import petgate as pg
from petgate.cli import run_pipeline
from petgate.triggers import band_bins


def test_smoothing_is_spatial_only_and_preserves_the_mean() -> None:
    frames = np.zeros((3, 21, 21))
    frames[1, 10, 10] = 1.0
    out = pg.smooth_frames(frames, 2.35)  # sigma = 1 voxel, kernel radius 2
    assert out[0].sum() == 0 and out[2].sum() == 0
    assert out[1].sum() == pytest.approx(1.0)
    assert out[1, 10, 13] == 0 and out[1, 10, 12] > 0
    assert out[1, 10, 11] / out[1, 10, 10] == pytest.approx(np.exp(-0.5))
    assert np.array_equal(pg.smooth_frames(frames, 0.0), frames)


def test_ticv_is_mean_over_sd_of_every_fourth_frame() -> None:
    rng = np.random.default_rng(0)
    frames = rng.poisson(9.0, size=(400, 3, 4)).astype(np.uint8)
    frames[:, 0, 0] = 7  # constant voxel: SD is zero
    ticv = pg.ticv_map(frames)
    assert ticv.shape == (3, 4)
    assert ticv[0, 0] == 0
    used = frames[::4, 1, 2]
    assert ticv[1, 2] == pytest.approx(used.mean() / used.std(ddof=1))


def test_circular_mask_radius() -> None:
    mask = pg.circular_mask((40, 40), margin_px=5)
    assert mask[20, 20] and not mask[0, 0]
    assert mask[20, 5] and not mask[20, 4]  # radius 15 around the centre at 19.5


def test_select_voxels_window() -> None:
    ticv = np.arange(100.0).reshape(10, 10)  # one zero, which is left out of the statistics
    mask = np.ones((10, 10), dtype=bool)
    values = ticv[ticv != 0]
    m, s = values.mean(), values.std(ddof=1)
    selected = pg.select_voxels(ticv, mask, (0.0, 1.0))
    assert selected.sum() == ((ticv > m) & (ticv <= m + s)).sum()
    assert not selected[0, 0]


def test_pca_is_uncentred_with_a_fixed_sign() -> None:
    rng = np.random.default_rng(1)
    t = np.arange(600) / 20
    wave = np.sin(2 * np.pi * 1.2 * t)
    x = 10.0 + np.outer(wave, [-3.0, 1.0, 0.5]) + 0.1 * rng.standard_normal((600, 3))
    scores, eigenvalues = pg.pca_scores(x, 3)
    assert np.all(np.diff(eigenvalues) <= 0)
    assert np.allclose(scores.T @ scores, np.diag(eigenvalues), atol=1e-6 * eigenvalues[0])
    # without centring, the first component follows the mean level, the second the wave
    assert scores[:, 0].min() > 0
    assert abs(np.corrcoef(scores[:, 1], wave)[0, 1]) > 0.99


def test_band_bins_include_exact_edges() -> None:
    assert band_bins(1500, 20.0, (0.1, 0.6)) == (8, 45)
    assert band_bins(1500, 1 / 0.05, (1.0, 3.5)) == (75, 262)


def test_bandpass_and_extrema_recover_a_sinusoid() -> None:
    fs, f = 20.0, 1.25
    t = (np.arange(1600) + 0.5) / fs
    y = np.sin(2 * np.pi * f * t) + 2.0 * np.sin(2 * np.pi * 0.2 * t) + 0.5
    filtered = pg.bandpass(y, fs, pg.CARDIAC_BAND_HZ)
    assert np.allclose(filtered, np.sin(2 * np.pi * f * t), atol=1e-9)
    minima, maxima = pg.find_extrema(filtered)
    assert np.all(minima[: maxima.size] < maxima) and np.all(maxima[:-1] < minima[1 : maxima.size])
    expected = (
        0.25 + np.arange(1, maxima.size + 1)
    ) / f  # the first maximum has no minimum before it
    assert np.allclose(pg.frame_time(maxima, fs), expected, atol=0.5 / fs + 1e-9)
    assert pg.dominant_frequency(y - 2.0 * np.sin(2 * np.pi * 0.2 * t), fs) == pytest.approx(f)


def test_close_peaks_are_merged_into_the_taller() -> None:
    y = np.zeros(60)
    y[[10, 14, 30, 50]] = [1.0, 2.0, 1.5, 1.0]  # 10 and 14 are within five samples
    y[[5, 22, 40]] = -1.0
    minima, maxima = pg.find_extrema(y)
    assert maxima.tolist() == [14, 30, 50]
    assert minima.tolist() == [5, 22, 40]


def test_pipeline_recovers_true_rates(dataset: pg.Dataset) -> None:
    result = run_pipeline(dataset)
    assert result.cardiac is not None and result.respiratory is not None
    assert result.cardiac.component >= 1 and result.respiratory.component >= 1
    truth = dataset.true_r_waves_s
    gates = pg.extrema_gates(
        pg.frame_time(result.cardiac.minima, result.fs),
        pg.frame_time(result.cardiac.maxima, result.fs),
        8,
    )
    assert pg.mean_rate_per_min(gates) == pytest.approx(
        float((60 / np.diff(truth)).mean()), rel=0.01
    )
    assert abs(result.cardiac.maxima.size - truth.size) <= 2
    breaths = np.asarray(dataset.meta["true_end_inspiration_s"])
    assert abs(result.respiratory.maxima.size - breaths.size) <= 1


def test_pet_maxima_keep_a_fixed_phase(dataset: pg.Dataset) -> None:
    """Maxima fall at a consistent point of the true cardiac cycle (arbitrary offset)."""
    result = run_pipeline(dataset)
    assert result.cardiac is not None
    truth, pet = dataset.true_r_waves_s, result.cardiac.triggers_s
    pet = pet[(pet > truth[0]) & (pet < truth[-1])]
    k = np.searchsorted(truth, pet, side="right") - 1
    phase = (pet - truth[k]) / (truth[k + 1] - truth[k])
    resultant = np.abs(np.exp(2j * np.pi * phase).mean())
    assert resultant > 0.9


def test_a_harmonic_rich_signal_is_overcounted() -> None:
    """Known limitation: a second harmonic inside the band adds extrema."""
    fs, f = 20.0, 1.1
    t = (np.arange(1500) + 0.5) / fs
    y = np.sin(2 * np.pi * f * t) + 0.9 * np.sin(2 * np.pi * 2 * f * t + 0.5)
    _, maxima = pg.find_extrema(pg.bandpass(y, fs, pg.CARDIAC_BAND_HZ))
    assert maxima.size > 1.5 * f * t[-1]
