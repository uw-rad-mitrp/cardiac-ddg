import numpy as np
import pytest

import petgate as pg


def test_extrema_gates_follow_the_original_layout() -> None:
    # rise 0.3 s (minimum to maximum), fall 0.5 s: cycle 0.8 s
    minima = np.array([0.0, 0.8, 1.6, 2.4])
    maxima = minima[:3] + 0.3
    gates = pg.extrema_gates(minima, maxima, 8)
    assert gates.n_cycles == 2 and gates.n_gates == 8
    start, stop = gates.start[:, 0], gates.stop[:, 0]
    assert start[0] == pytest.approx(0.3 - 0.3 / 8)  # gate 0 straddles the maximum
    assert stop[0] == pytest.approx(0.3 + 0.5 / 8)
    assert np.allclose(stop[1:4] - start[1:4], 0.5 / 4)  # the rest of the fall
    assert start[4] == pytest.approx(0.8 - 0.5 / 8)  # gate 4 straddles the minimum
    assert stop[4] == pytest.approx(0.8 + 0.3 / 8)
    assert np.allclose(stop[5:] - start[5:], 0.3 / 4)  # the rest of the rise
    assert np.allclose(start[1:], stop[:-1])  # contiguous within the cycle
    assert gates.start[0, 1] == pytest.approx(stop[-1])  # and across cycles
    assert np.allclose(gates.cycle_s, 0.8)
    assert pg.mean_rate_per_min(gates) == pytest.approx(75.0)


def test_ecg_gates_are_centred_on_the_r_wave_and_reject_by_window() -> None:
    triggers = np.array([0.0, 0.8, 1.6, 4.0, 4.8, 5.1])
    gates, accepted = pg.ecg_gates(triggers, 8, (0.6, 1.0))
    assert accepted.tolist() == [True, True, False, True, False]
    assert gates.n_cycles == 3
    assert np.allclose(gates.start[0], np.array([0.0, 0.8, 4.0]) - 0.05)
    assert np.allclose(gates.stop - gates.start, 0.1)
    assert pg.mean_rate_per_min(gates) == pytest.approx(75.0)
    frames = pg.assign_frames(120, 0.05, gates)
    assert np.all(frames[32:79] == -1)  # the rejected cycle is not gated
    assert frames[:4].tolist() == [0, 1, 1, 2]


def test_gated_mean_counts_and_dual_shape() -> None:
    rng = np.random.default_rng(2)
    frames = rng.integers(0, 9, size=(200, 5, 5), dtype=np.uint8)
    cardiac = np.arange(200) % 8
    series = pg.gated_mean(frames, cardiac, 8)
    assert series.frames_per_gate.tolist() == [25] * 8
    assert np.allclose(series.images[3], frames[cardiac == 3].mean(axis=0))
    resp = (np.arange(200) // 8) % 4
    dual = pg.gated_mean(frames, cardiac, 8, resp, 4)
    assert dual.images.shape == (8, 4, 5, 5)
    assert dual.frames_per_gate.sum() == 200 and dual.fraction_used == 1.0


def test_running_rate_breaks_at_rejected_cycles() -> None:
    triggers = np.concatenate([np.arange(0.0, 8.0, 0.8), np.arange(12.0, 20.0, 0.8)])
    gates, _ = pg.ecg_gates(triggers, 8, (0.6, 1.0))
    t, rate = pg.running_rate(gates, 6)
    assert t.size == gates.n_cycles - 5
    assert np.nanmax(np.abs(rate - 75.0)) < 1e-9
    assert np.isnan(rate).sum() == 5 and np.isfinite(rate[0]) and np.isfinite(rate[-1])
