"""Command-line interface: ``petgate make-data`` and ``petgate run``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from petgate.gating import (
    assign_frames,
    ecg_gates,
    extrema_gates,
    gated_mean,
    mean_rate_per_min,
)
from petgate.io import Dataset, load_dataset, save_dataset
from petgate.synthetic import SCENARIOS, simulate
from petgate.triggers import PipelineResult, extract_triggers, frame_time

N_CARDIAC_GATES = 8
N_RESPIRATORY_GATES = 4


def run_pipeline(dataset: Dataset) -> PipelineResult:
    """Extract the signals with the smoothing width stored in the dataset."""
    return extract_triggers(
        dataset.frames, dataset.frame_duration_s, smooth_fwhm_px=dataset.smooth_fwhm_px
    )


def summarise(dataset: Dataset, result: PipelineResult) -> dict[str, object]:
    """Numbers that the Python and JavaScript implementations must both reproduce."""
    n = dataset.frames.shape[0]
    ecg = dataset.ecg_triggers_s
    gates_ecg, accepted = ecg_gates(ecg, N_CARDIAC_GATES, dataset.ecg_accept_window_s)
    truth = 60.0 / np.diff(dataset.true_r_waves_s)
    out: dict[str, object] = {
        "name": dataset.name,
        "n_selected_voxels": int(result.selected.sum()),
        "dominant_hz": np.round(result.dominant_hz, 6).tolist(),
        "ecg": {
            "n_triggers": int(ecg.size),
            "n_cycles_accepted": int(accepted.sum()),
            "pct_cycles_rejected": round(100 * float(1 - accepted.mean()), 2),
            "mean_rate_per_min": round(mean_rate_per_min(gates_ecg), 4),
            "frames_per_gate": gated_mean(
                dataset.frames,
                assign_frames(n, dataset.frame_duration_s, gates_ecg),
                N_CARDIAC_GATES,
            ).frames_per_gate.tolist(),
        },
        "truth": {
            "n_r_waves": int(dataset.true_r_waves_s.size),
            "mean_rate_per_min": round(float(truth.mean()), 4),
        },
    }
    for label, sig, n_gates in (
        ("cardiac", result.cardiac, N_CARDIAC_GATES),
        ("respiratory", result.respiratory, N_RESPIRATORY_GATES),
    ):
        if sig is None:
            out[label] = None
            continue
        gates = extrema_gates(
            frame_time(sig.minima, result.fs), frame_time(sig.maxima, result.fs), n_gates
        )
        out[label] = {
            "component": sig.component,
            "dominant_hz": round(sig.dominant_hz, 6),
            "minima": sig.minima.tolist(),
            "maxima": sig.maxima.tolist(),
            "n_cycles": gates.n_cycles,
            "mean_rate_per_min": round(mean_rate_per_min(gates), 4),
            "frames_per_gate": gated_mean(
                dataset.frames, assign_frames(n, dataset.frame_duration_s, gates), n_gates
            ).frames_per_gate.tolist(),
        }
    return out


def _make_data(args: argparse.Namespace) -> None:
    out = Path(args.out)
    for scenario in SCENARIOS.values():
        dataset = simulate(scenario)
        save_dataset(out, dataset)
        result = run_pipeline(dataset)
        (out / f"{dataset.name}.reference.json").write_text(
            json.dumps(summarise(dataset, result), indent=1) + "\n", encoding="utf-8"
        )
        print(f"wrote {out / dataset.name}.json and .reference.json")
    index = [
        {"name": s.name, "title": s.title, "description": s.description} for s in SCENARIOS.values()
    ]
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")


def _run(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.data, args.name)
    result = run_pipeline(dataset)
    summary = summarise(dataset, result)
    if args.json:
        print(json.dumps(summary, indent=1))
        return
    print(
        f"{dataset.meta['title']}: {dataset.frames.shape[0]} frames of "
        f"{dataset.frame_duration_s * 1000:.0f} ms, {summary['n_selected_voxels']} voxels kept"
    )
    for label in ("cardiac", "respiratory"):
        sig = summary[label]
        if not isinstance(sig, dict):
            print(f"  {label}: no component in band")
            continue
        print(
            f"  {label}: component {sig['component'] + 1}, {sig['dominant_hz']:.2f} Hz, "
            f"{len(sig['maxima'])} maxima, {sig['n_cycles']} gated cycles, "
            f"{sig['mean_rate_per_min']:.1f}/min"
        )
    ecg, truth = summary["ecg"], summary["truth"]
    assert isinstance(ecg, dict) and isinstance(truth, dict)
    print(
        f"  ECG recording: {ecg['n_triggers']} triggers, {ecg['mean_rate_per_min']:.1f}/min, "
        f"{ecg['pct_cycles_rejected']:.0f}% of cycles rejected"
    )
    print(f"  truth: {truth['n_r_waves']} R waves, {truth['mean_rate_per_min']:.1f}/min")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="petgate", description=__doc__)
    sub = parser.add_subparsers(required=True)
    make = sub.add_parser("make-data", help="generate the synthetic datasets and reference results")
    make.add_argument("--out", default="web/data")
    make.set_defaults(func=_make_data)
    run = sub.add_parser("run", help="extract triggers from a dataset")
    run.add_argument("name", choices=sorted(SCENARIOS))
    run.add_argument("--data", default="web/data")
    run.add_argument("--json", action="store_true", help="print the full summary as JSON")
    run.set_defaults(func=_run)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
