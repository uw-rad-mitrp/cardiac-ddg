# petgate

[![CI](https://github.com/uw-rad-mitrp/cardiac-ddg/actions/workflows/ci.yml/badge.svg)](https://github.com/uw-rad-mitrp/cardiac-ddg/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Live demo: <https://uw-rad-mitrp.github.io/cardiac-ddg/>**

Cardiac and respiratory gating triggers taken from PET frames themselves, with no ECG or
breathing belt. This repository is a worked example of the method in

> Randell CR, Su K-H, Spangler-Bickell M, McMillan AB. *Image-derived cardiac gating for ¹³N-ammonia PET: agreement with
> ECG gating depends on ECG quality.*

It contains two implementations that read the same synthetic data and give the same extrema and gates:

| Part | Where | What it is |
|---|---|---|
| Python library | `src/petgate/` | The reference implementation, the data generator and the agreement statistics |
| Website | `web/` | A static page that runs the method in the browser and plots each step |
| Shared data | `web/data/` | Two synthetic acquisitions, read by both |

All data here are simulated. Nothing in this repository is patient data.

## The method

The steps follow the MATLAB pipeline used for the paper; `docs/original-pipeline.md` maps each
step to the original script and says what the available scripts do not show.

1. **Smooth.** Smooth every 50-ms frame with a Gaussian kernel of 12-mm full width at half
   maximum.
2. **Screen voxels.** For each voxel compute tICV, the temporal mean divided by the temporal
   standard deviation, from every fourth frame. Inside a circular mask (five pixels smaller in
   radius than the field of view), keep voxels with tICV more than 0.842 and at most 2.326
   standard deviations above the mean tICV.
3. **Decompose.** Multiply each kept time course by its voxel's tICV and apply principal
   component analysis without mean-centering; take the first 15 temporal components and set
   aside the first, which carries the mean image.
4. **Select.** Find each remaining component's strongest frequency. The first one in
   1.0–3.5 Hz is cardiac; the first one in 0.1–0.6 Hz is respiratory.
5. **Locate extrema.** Band-pass the selected component to its band and find its maxima and
   minima, at least 0.25 s apart and forced to alternate.
6. **Gate.** A cycle runs from one maximum to the next. Gate 1 straddles the maximum and
   gate 5 the minimum, each one-eighth of the cycle long; gates 2–4 and 6–8 divide the rest of
   the fall and of the rise (8 cardiac gates, or 8 × 4 with respiration).

ECG gating, the comparator, divides each R-R interval into eight equal gates with gate 1
centered on the R wave and rejects cycles outside a fixed acceptance window. Heart rate is the
mean over gated cycles of 60 / cycle duration, so the ECG rate uses accepted cycles only and
cannot fall outside the acceptance window.

### Implementation details the paper does not fix

| Detail | Choice here |
|---|---|
| Band-pass filter | Ideal filter in the frequency domain: keep the bins inside the band, zero the rest |
| Sign of a component | Flipped so that its largest voxel loading is positive (PCA signs are arbitrary) |
| Flat-topped peaks | Reported at the first sample, as MATLAB `findpeaks` does |

Everything else follows the paper: the leading component of the uncentered PCA carries the
mean image and is set aside, and of the remaining components the one with the largest
eigenvalue whose strongest frequency lies in a band is used.

The registration step of the paper (non-rigid, vendor software) is not part of this example.

## The two datasets

Each is 75 s of 40 × 40 frames at 50 ms (1,500 frames, 5-mm pixels): a left-ventricular ring
that contracts with the heartbeat, a blood pool, a liver and a body outline, all moving with
respiration, with Poisson noise. The true R-wave times are stored, so results can be checked
against the truth.

| Name | Scenario | ECG recording | ECG acceptance window |
|---|---|---|---|
| `rest_clean_ecg` | Steady rhythm near 66 beats/min, quiet breathing | Every R wave kept | 750–1,100 ms |
| `stress_poor_ecg` | Heart rate falling from 104 to 88 beats/min, deeper and faster breathing, half the counts | Runs of R waves lost, false triggers added | 500–800 ms |

Results with the paper's settings:

| Dataset | True heart rate | PET-derived | ECG recording, accepted cycles | ECG cycles rejected |
|---|---|---|---|---|
| `rest_clean_ecg` | 66.3 /min (82 beats) | 66.4 /min (82 maxima) | 66.3 /min (81 cycles) | 0% |
| `stress_poor_ecg` | 92.7 /min (116 beats) | 92.9 /min (116 maxima) | 96.1 /min (32 cycles) | 38% |

Two limits of the method that the synthetic data make visible:

- **Harmonics.** The 1.0–3.5 Hz band admits the second harmonic of resting heart rates, and
  extrema need only be 0.25 s apart. A cardiac waveform rich in harmonics therefore yields
  extra maxima and an inflated rate. The shipped datasets use a raised-cosine contraction,
  for which this does not happen. `test_a_harmonic_rich_signal_is_overcounted` shows the effect.
- **Counts.** With one-fifth of the shipped counts, noise inside the band adds extrema in the
  same way (92 maxima for 82 beats in the rest dataset).

## Python

Requires Python 3.12 or newer, NumPy 2.1+ and SciPy 1.14+.

```bash
git clone https://github.com/uw-rad-mitrp/cardiac-ddg.git && cd cardiac-ddg
uv sync                 # creates .venv from uv.lock, with the dev tools
```

Without [uv](https://docs.astral.sh/uv/): `python -m venv .venv && source .venv/bin/activate && pip install -e . --group dev` (pip 25.1+).

```python
import petgate as pg

ds = pg.load_dataset("web/data", "stress_poor_ecg")
res = pg.extract_triggers(ds.frames, ds.frame_duration_s, smooth_fwhm_px=12.0 / 5.0)

card = res.cardiac
gates = pg.extrema_gates(pg.frame_time(card.minima, res.fs), pg.frame_time(card.maxima, res.fs), 8)
print(pg.mean_rate_per_min(gates))  # 92.9
frame_gate = pg.assign_frames(len(ds.frames), ds.frame_duration_s, gates)
series = pg.gated_mean(ds.frames, frame_gate, 8)  # series.images: (8, 40, 40)

ecg, accepted = pg.ecg_gates(ds.ecg_triggers_s, 8, ds.ecg_accept_window_s)
print(pg.mean_rate_per_min(ecg), 1 - accepted.mean())  # 96.1, 0.38
```

`extract_triggers` accepts any array with time on the first axis, 2-D or 3-D frames. Every
step is also available on its own (`smooth_frames`, `ticv_map`, `select_voxels`, `pca_scores`,
`dominant_frequency`, `bandpass`, `find_extrema`). `petgate.bland_altman` and `petgate.lin_ccc`
give the agreement statistics of the paper, including exact confidence intervals for the
limits of agreement.

Command line:

```bash
petgate run stress_poor_ecg     # summary of one dataset
petgate make-data               # regenerate web/data (deterministic, fixed seeds)
```

## Website

No build step. The page uses standard ES modules and one vendored library, D3 7.9.2
(`web/vendor/`, ISC license), so it works offline.

```bash
python -m http.server --directory web 8000     # then open http://localhost:8000
```

Opening `index.html` directly from disk does not work, because browsers block data loading
from `file://` pages. The live site is this `web/` folder, deployed to GitHub Pages by `.github/workflows/pages.yml`.

## Shared data format

| File | Content |
|---|---|
| `<name>.json` | Frame duration, voxel size, smoothing width, ECG recording and its acceptance window, true R-wave and end-inspiration times, generator settings, and the frames under `frames_b64`: `uint8`, shape (time, y, x), C order, base64 |
| `<name>.reference.json` | Results of the Python pipeline, which the JavaScript tests must reproduce |
| `index.json` | List of datasets |

JSON with base64 was chosen because Python and every browser read it without extra packages
and any static host serves it.

To use your own frames, write them in the same form (`petgate.save_dataset`) and add an entry to `index.json`.

## Tests

```bash
uv run pytest   # method, gating, statistics, and that web/data matches the generator
npm test        # JavaScript reproduces the Python reference results (Node 22+, no packages)
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

On both datasets the JavaScript implementation selects the same voxels and components and gives
the same extrema (frame for frame) and the same number of frames in every gate as the Python one.

## Citation

If you use this code, please cite the paper above; `CITATION.cff` has the details.

## License

Apache License 2.0; see `LICENSE`. The vendored D3 in `web/vendor/` is under the ISC license.

The reconstruction and registration software used in the paper are proprietary and are not
part of this repository.
