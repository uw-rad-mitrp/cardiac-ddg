// Trigger extraction from short PET frames, following the MATLAB pipeline of the
// paper. Mirrors src/petgate/triggers.py function for function; tests/js/parity.test.js checks both against the same
// reference results.

export const CARDIAC_BAND_HZ = [1.0, 3.5];
export const RESPIRATORY_BAND_HZ = [0.1, 0.6];
export const Z_WINDOW = [0.842, 2.326];
export const N_COMPONENTS = 15;
export const MASK_MARGIN_PX = 5;
export const SMOOTH_FWHM_MM = 12.0;
export const TICV_FRAME_STEP = 4; // tICV is estimated from every fourth frame
export const FIRST_COMPONENT = 1; // component 0 of the uncentred PCA carries the mean image
export const MIN_EXTREMUM_DISTANCE = 5; // frames
const FWHM_PER_SIGMA = 2.35; // as in the MATLAB code

function gaussianKernel(fwhmPx) {
  const sigma = fwhmPx / FWHM_PER_SIGMA;
  const radius = Math.ceil(2 * sigma);
  const kernel = new Float64Array(2 * radius + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) sum += kernel[i + radius] = Math.exp((-0.5 * i * i) / (sigma * sigma));
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  return { kernel, radius };
}

/**
 * Gaussian-smooth every frame in space (not in time): separable kernel truncated
 * at ceil(2 sigma) voxels, edges replicated. Returns a Float64Array.
 */
export function smoothFrames(frames, shape, fwhmPx) {
  const [nT, ny, nx] = shape;
  const out = Float64Array.from(frames);
  if (!(fwhmPx > 0)) return out;
  const { kernel, radius } = gaussianKernel(fwhmPx);
  const line = new Float64Array(Math.max(ny, nx));
  const pass = (offset, stride, n) => {
    for (let i = 0; i < n; i++) line[i] = out[offset + i * stride];
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += kernel[k + radius] * line[Math.min(n - 1, Math.max(0, i + k))];
      }
      out[offset + i * stride] = acc;
    }
  };
  for (let t = 0; t < nT; t++) {
    const base = t * ny * nx;
    for (let x = 0; x < nx; x++) pass(base + x, nx, ny); // along y, as the first spatial axis
    for (let y = 0; y < ny; y++) pass(base + y * nx, 1, nx);
  }
  return out;
}

/** Temporal mean / SD (ddof = 1) per voxel from every step-th frame. frames: flat, time-major. */
export function ticvMap(frames, nT, nVox, step = TICV_FRAME_STEP) {
  const mean = new Float64Array(nVox);
  const sumSq = new Float64Array(nVox);
  let n = 0;
  for (let t = 0; t < nT; t += step, n++) {
    for (let v = 0, o = t * nVox; v < nVox; v++, o++) mean[v] += frames[o];
  }
  for (let v = 0; v < nVox; v++) mean[v] /= n;
  for (let t = 0; t < nT; t += step) {
    for (let v = 0, o = t * nVox; v < nVox; v++, o++) {
      const d = frames[o] - mean[v];
      sumSq[v] += d * d;
    }
  }
  const ticv = new Float64Array(nVox);
  for (let v = 0; v < nVox; v++) {
    const sd = Math.sqrt(sumSq[v] / (n - 1));
    ticv[v] = sd > 0 ? mean[v] / sd : 0;
  }
  return { ticv, mean };
}

/** Circular mask whose radius is marginPx smaller than that of the field of view. */
export function circularMask(ny, nx, marginPx = MASK_MARGIN_PX) {
  const radius = Math.min(ny, nx) / 2 - marginPx;
  const mask = new Uint8Array(ny * nx);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const dy = y - (ny - 1) / 2, dx = x - (nx - 1) / 2;
      mask[y * nx + x] = dy * dy + dx * dx <= radius * radius ? 1 : 0;
    }
  }
  return mask;
}

/** Voxels with mean + zLo*SD < tICV <= mean + zHi*SD; statistics over non-zero tICV in the mask. */
export function selectVoxels(ticv, mask, zWindow = Z_WINDOW) {
  let n = 0, m = 0;
  for (let v = 0; v < ticv.length; v++) if (mask[v] && ticv[v] !== 0) { n++; m += ticv[v]; }
  m /= n;
  let ss = 0;
  for (let v = 0; v < ticv.length; v++) if (mask[v] && ticv[v] !== 0) ss += (ticv[v] - m) ** 2;
  const s = Math.sqrt(ss / (n - 1));
  const lo = m + zWindow[0] * s, hi = m + zWindow[1] * s;
  const selected = [];
  for (let v = 0; v < ticv.length; v++) {
    if (mask[v] && ticv[v] !== 0 && ticv[v] > lo && ticv[v] <= hi) selected.push(v);
  }
  return { selected, lo, hi };
}

/** Eigen-decomposition of a symmetric matrix (flat, n x n) by cyclic Jacobi rotations. */
export function symmetricEigen(a, n) {
  const A = Float64Array.from(a);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0, diag = 0;
    for (let i = 0; i < n; i++) {
      diag += A[i * n + i] ** 2;
      for (let j = i + 1; j < n; j++) off += A[i * n + j] ** 2;
    }
    if (off <= 1e-22 * diag) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (apq === 0) continue;
        const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
          const vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  return {
    values: order.map((i) => A[i * n + i]),
    vector: (rank) => {
      const col = order[rank], out = new Float64Array(n);
      for (let k = 0; k < n; k++) out[k] = V[k * n + col];
      return out;
    },
  };
}

/**
 * Temporal principal components of the selected voxel time courses, each multiplied
 * by its weight, without mean-centring (eigenvectors of X^T X, scores X v).
 * Sign convention: each component's largest-magnitude loading is positive.
 */
export function pcaScores(frames, nT, nVox, selected, weights, nComponents = N_COMPONENTS) {
  const S = selected.length;
  const X = new Float64Array(nT * S);
  for (let t = 0; t < nT; t++) {
    for (let j = 0; j < S; j++) X[t * S + j] = frames[t * nVox + selected[j]] * weights[selected[j]];
  }
  const C = new Float64Array(S * S);
  for (let t = 0; t < nT; t++) {
    const row = t * S;
    for (let i = 0; i < S; i++) {
      const xi = X[row + i];
      if (xi === 0) continue;
      for (let j = i; j < S; j++) C[i * S + j] += xi * X[row + j];
    }
  }
  for (let i = 0; i < S; i++) for (let j = i; j < S; j++) C[j * S + i] = C[i * S + j];
  const eig = symmetricEigen(C, S);
  const k = Math.min(nComponents, S);
  const scores = [], loadings = [];
  for (let c = 0; c < k; c++) {
    const v = eig.vector(c);
    let pivot = 0;
    for (let j = 1; j < S; j++) if (Math.abs(v[j]) > Math.abs(v[pivot])) pivot = j;
    if (v[pivot] < 0) for (let j = 0; j < S; j++) v[j] = -v[j];
    const score = new Float64Array(nT);
    for (let t = 0; t < nT; t++) {
      let acc = 0;
      for (let j = 0; j < S; j++) acc += X[t * S + j] * v[j];
      score[t] = acc;
    }
    scores.push(score);
    loadings.push(v);
  }
  return { scores, loadings, explainedVariance: eig.values.slice(0, k) };
}

/** Real discrete Fourier transform, bins 0..floor(n/2). Direct O(n^2) evaluation. */
export function rdft(y) {
  const n = y.length, half = Math.floor(n / 2);
  const cos = new Float64Array(n), sin = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = Math.sin((2 * Math.PI * i) / n);
  }
  const re = new Float64Array(half + 1), im = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) {
    let a = 0, b = 0;
    for (let t = 0, idx = 0; t < n; t++, idx = (idx + k) % n) {
      a += y[t] * cos[idx];
      b -= y[t] * sin[idx];
    }
    re[k] = a;
    im[k] = b;
  }
  return { re, im, cos, sin };
}

/** One-sided periodogram |DFT|^2 and its frequency axis in Hz. */
export function periodogram(y, fs) {
  const { re, im } = rdft(y);
  const power = new Float64Array(re.length), freqs = new Float64Array(re.length);
  for (let k = 0; k < re.length; k++) {
    power[k] = k === 0 ? 0 : re[k] * re[k] + im[k] * im[k];
    freqs[k] = (k * fs) / y.length;
  }
  return { freqs, power };
}

/** Frequency (> 0) at which the periodogram is largest. */
export function dominantFrequency(spectrum) {
  let best = 1;
  for (let k = 2; k < spectrum.power.length; k++) if (spectrum.power[k] > spectrum.power[best]) best = k;
  return spectrum.freqs[best];
}

/** Ideal band-pass: keep DFT bins with band[0] <= f <= band[1], zero the rest. */
export function bandpass(y, fs, band) {
  const n = y.length;
  const { re, im, cos, sin } = rdft(y);
  const out = new Float64Array(n);
  const kLo = Math.max(1, Math.ceil((band[0] * n) / fs - 1e-9));
  const kHi = Math.min(re.length - 1, Math.floor((band[1] * n) / fs + 1e-9));
  for (let k = kLo; k <= kHi; k++) {
    const weight = n % 2 === 0 && k === n / 2 ? 1 : 2;
    for (let t = 0, idx = 0; t < n; t++, idx = (idx + k) % n) {
      out[t] += weight * (re[k] * cos[idx] - im[k] * sin[idx]);
    }
  }
  for (let t = 0; t < n; t++) out[t] /= n;
  return out;
}

/**
 * Indices of local maxima more than minDistance samples apart. A flat-topped peak is
 * reported at its first sample; the ends are never peaks; a lower peak within
 * minDistance samples of a taller one is dropped (MATLAB findpeaks MinPeakDistance).
 */
function peaks(y, minDistance, sign = 1) {
  const n = y.length, found = [];
  const at = (i) => sign * y[i];
  for (let i = 1; i < n - 1; ) {
    if (at(i) > at(i - 1)) {
      let j = i;
      while (j < n - 1 && at(j + 1) === at(j)) j++;
      if (j < n - 1 && at(j + 1) < at(j)) found.push(i);
      i = j + 1;
    } else i++;
  }
  const order = found.map((_, k) => k).sort((a, b) => at(found[b]) - at(found[a]) || a - b);
  const keep = new Uint8Array(found.length).fill(1);
  for (const k of order) {
    if (!keep[k]) continue;
    for (let m = 0; m < found.length; m++) {
      if (m !== k && Math.abs(found[m] - found[k]) <= minDistance) keep[m] = 0;
    }
  }
  return found.filter((_, k) => keep[k]);
}

/** Frame indices of alternating minima and maxima: minima[j] < maxima[j] < minima[j + 1]. */
export function findExtrema(y, minDistance = MIN_EXTREMUM_DISTANCE) {
  const maxima = peaks(y, minDistance), minima = peaks(y, minDistance, -1);
  for (let j = 0; j < Math.min(maxima.length, minima.length); ) {
    if (maxima[j] < minima[j]) maxima.splice(j, 1);
    else j++;
  }
  for (let j = 0; j < Math.min(maxima.length, minima.length) - 1; ) {
    if (maxima[j] > minima[j + 1]) minima.splice(j + 1, 1);
    else j++;
  }
  return { minima, maxima };
}

/** Time (s) of the centre of each frame. */
export const frameTime = (indices, fs) => Array.from(indices, (i) => (i + 0.5) / fs);

function extract(scores, dominant, fs, band, minDistance, first) {
  const component = dominant.findIndex((f, k) => k >= first && f >= band[0] - 1e-9 && f <= band[1] + 1e-9);
  if (component < 0) return null;
  const signal = bandpass(scores[component], fs, band);
  const { minima, maxima } = findExtrema(signal, minDistance);
  return { component, dominantHz: dominant[component], signal, minima, maxima, triggers: frameTime(maxima, fs) };
}

/**
 * Full pipeline. frames: flat typed array (time-major); shape: [nT, ny, nx].
 * options.smoothFwhmPx is the Gaussian smoothing width in voxels (the paper used 12 mm).
 * cardiac or respiratory is null when no candidate component has its dominant frequency in the band.
 */
export function extractTriggers(frames, shape, frameDurationS, options = {}) {
  const {
    smoothFwhmPx = 0, zWindow = Z_WINDOW, nComponents = N_COMPONENTS, cardiacBandHz = CARDIAC_BAND_HZ,
    respiratoryBandHz = RESPIRATORY_BAND_HZ, maskMarginPx = MASK_MARGIN_PX,
    minExtremumDistance = MIN_EXTREMUM_DISTANCE, firstComponent = FIRST_COMPONENT,
  } = options;
  const [nT, ny, nx] = shape;
  const nVox = ny * nx, fs = 1 / frameDurationS;
  const smoothed = smoothFrames(frames, shape, smoothFwhmPx);
  const { ticv, mean } = ticvMap(smoothed, nT, nVox);
  const mask = circularMask(ny, nx, maskMarginPx);
  const { selected, lo, hi } = selectVoxels(ticv, mask, zWindow);
  if (selected.length < 2) throw new Error("Fewer than two voxels passed the tICV window.");
  const pca = pcaScores(smoothed, nT, nVox, selected, ticv, nComponents);
  const spectra = pca.scores.map((s) => periodogram(s, fs));
  const dominantHz = spectra.map(dominantFrequency);
  return {
    fs, ticv, mean, mask, selected, ticvWindow: [lo, hi],
    scores: pca.scores, explainedVariance: pca.explainedVariance, spectra, dominantHz,
    cardiac: extract(pca.scores, dominantHz, fs, cardiacBandHz, minExtremumDistance, firstComponent),
    respiratory: extract(pca.scores, dominantHz, fs, respiratoryBandHz, minExtremumDistance, firstComponent),
  };
}
