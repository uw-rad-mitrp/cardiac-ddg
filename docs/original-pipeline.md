# Correspondence with the original MATLAB pipeline

The paper's pipeline was written in MATLAB around the Duetto list-mode reconstruction toolbox
(GE HealthCare). This note maps each step of `petgate` to the script it follows, and lists what
the scripts available to us do not show.

| Step | Original script | What it does | In `petgate` |
|---|---|---|---|
| Frame reconstruction | `step1_reconFrameStack.m` | 50-ms frames, TOF-OSEM, 4 iterations, 128 × 128, 600-mm field of view, no attenuation correction | Not reproduced; frames are the input |
| Smoothing | `step2_smoothing.m` | `imgaussfilt3` with σ = 12 mm / voxel size / 2.35 on every frame | `smooth_frames` (same kernel truncation and edge handling) |
| tICV | `step3_signalCalculationPCA0629.m` | Mean and SD over every fourth frame, each divided by its maximum; ratio; zero SD replaced by a small number | `ticv_map`. The two normalisations rescale tICV by a constant and do not change which voxels pass |
| Mask | same | Circle of radius N/2 − 5 pixels, every slice | `circular_mask` |
| Window | same | Keep mean + 0.842 SD < tICV ≤ mean + 2.326 SD, statistics over non-zero values in the mask | `select_voxels` |
| Weighting | same | Each kept time course is multiplied by its voxel's tICV | `extract_triggers` |
| PCA | same | Eigendecomposition of X Xᵀ, no mean-centering | `pca_scores` (SVD of X, the same components) |
| Component | same | The second-largest component (the first is set aside) | The first is set aside; of the rest, the first whose strongest frequency is in the band, as the paper states |
| Extrema | same | `findpeaks(±signal, 'MinPeakDistance', 5)`, then maxima and minima forced to alternate, starting with a minimum | `find_extrema` |
| PET gates | `gateEventsLm12.m` | Eight gates per cycle built from minima and maxima as described in the README | `extrema_gates`, generalised to any even number of gates |
| ECG gates | `step1_ekgGatedRecon.m` | Eight equal gates per R-R interval, shifted by half a gate of the first cycle; cycles outside `[lowerRejLimit, upperRejLimit]` ms removed; first 720 s kept | `ecg_gates` |
| Heart rate | `hr_compute.m` | Per cycle, 60 / (stop of gate 8 − start of gate 1); scan mean of these; six-cycle running mean for the plot | `cycle_rates`, `mean_rate_per_min`, `running_rate` |
| Gated reconstruction | `step1_ekgGatedRecon.m`, `step0_nongatedRecon.m` | TOF-BSREM, β = 70, 2 iterations × 34 subsets, 128 × 128, 357-mm field of view | Replaced by averaging the frames in each gate (`gated_mean`) |
| Registration | `step5_qf2_*.m` | Q.Freeze 2, four resolution levels | Not reproduced |

## Notes

- The archive holds the January 2023 versions of the signal and gating scripts; the authors
  confirm that the versions run in 2024 were unchanged in these steps. Selection of the
  component by dominant frequency and the band-pass filter are described in the paper; the
  stored cardiac signals of three acquisitions have their power in 1.0–3.5 Hz.
- The 2023 script zeroes samples flagged by `rmoutliers` before peak detection. The stored
  signals contain no zeroed samples and have extrema throughout, so this step is left out.
- A rule in the 2023 script meant to drop extrema more than twice the mean spacing apart has
  no effect as written (`diff` is called with two scalars) and is not reproduced.
