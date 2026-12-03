"""petgate: image-derived cardiac and respiratory gating triggers for PET.

The package implements the trigger-extraction method of Randell and McMillan,
"Image-derived cardiac gating for 13N-ammonia PET: agreement with ECG gating
depends on ECG quality", on a series of short reconstructed frames:

1. smooth every frame and screen voxels by their temporal inverse coefficient
   of variation (tICV);
2. apply tICV-weighted, uncentred principal component analysis to the retained
   voxel time courses;
3. pick the cardiac and respiratory components by dominant frequency;
4. band-pass each, locate its alternating minima and maxima, and build the
   gates of every cycle from them.
"""

from petgate.agreement import Agreement, bland_altman, lin_ccc
from petgate.gating import (
    GatedSeries,
    Gates,
    assign_frames,
    cycle_rates,
    ecg_gates,
    extrema_gates,
    gated_mean,
    mean_rate_per_min,
    running_rate,
)
from petgate.io import Dataset, load_dataset, save_dataset
from petgate.synthetic import SCENARIOS, Scenario, simulate
from petgate.triggers import (
    CARDIAC_BAND_HZ,
    RESPIRATORY_BAND_HZ,
    PipelineResult,
    SignalResult,
    bandpass,
    circular_mask,
    dominant_frequency,
    extract_triggers,
    find_extrema,
    frame_time,
    pca_scores,
    select_voxels,
    smooth_frames,
    ticv_map,
)

__version__ = "0.2.0"

__all__ = [
    "CARDIAC_BAND_HZ",
    "RESPIRATORY_BAND_HZ",
    "SCENARIOS",
    "Agreement",
    "Dataset",
    "GatedSeries",
    "Gates",
    "PipelineResult",
    "Scenario",
    "SignalResult",
    "assign_frames",
    "bandpass",
    "bland_altman",
    "circular_mask",
    "cycle_rates",
    "dominant_frequency",
    "ecg_gates",
    "extract_triggers",
    "extrema_gates",
    "find_extrema",
    "frame_time",
    "gated_mean",
    "lin_ccc",
    "load_dataset",
    "mean_rate_per_min",
    "pca_scores",
    "running_rate",
    "save_dataset",
    "select_voxels",
    "simulate",
    "smooth_frames",
    "ticv_map",
]
