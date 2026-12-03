// Gate boundaries from PET-derived extrema or ECG triggers, and gated averages.
// Mirrors src/petgate/gating.py. Gates are { start, stop }: arrays of nGates
// Float64Arrays, one value per cycle, in seconds.

export const RUNNING_MEAN_CYCLES = 6;

const nCyclesOf = (gates) => (gates.start.length ? gates.start[0].length : 0);

/** Duration of each cycle: last gate's stop minus first gate's start. */
export function cycleDurations(gates) {
  const first = gates.start[0], last = gates.stop[gates.stop.length - 1];
  return Float64Array.from(first, (a, c) => last[c] - a);
}

/**
 * Gates of a PET-derived signal from alternating minima and maxima (times in s,
 * minima[j] < maxima[j] < minima[j + 1]). Gate 0 spans the maximum from rise/n
 * before it to fall/n after it, the next n/2 - 1 gates divide the rest of the
 * fall equally, gate n/2 spans the minimum, and the rest divide the next rise.
 */
export function extremaGates(minima, maxima, nGates) {
  if (nGates < 4 || nGates % 2) throw new Error("nGates must be even and at least 4.");
  const nCycles = Math.max(0, Math.min(minima.length - 1, maxima.length) - 1);
  const half = nGates / 2;
  const edges = Array.from({ length: nGates + 1 }, () => new Float64Array(nCycles));
  for (let c = 0; c < nCycles; c++) {
    const lo = minima[c], hi = maxima[c], loNext = minima[c + 1], hiNext = maxima[c + 1];
    const rise = hi - lo, fall = loNext - hi, riseNext = hiNext - loNext;
    edges[0][c] = hi - rise / nGates;
    for (let g = 1; g <= half; g++) {
      edges[g][c] = hi + (fall * (2 * g - 1)) / nGates;
      edges[half + g][c] = loNext + (riseNext * (2 * g - 1)) / nGates;
    }
  }
  return { start: edges.slice(0, nGates), stop: edges.slice(1) };
}

/**
 * Equal gates between successive ECG triggers, shifted earlier by half a gate of
 * the first cycle so that gate 0 is centred on the R wave. Cycles outside
 * acceptWindowS are rejected. Returns the accepted gates and one flag per cycle.
 */
export function ecgGates(triggers, nGates, acceptWindowS) {
  const n = Math.max(0, triggers.length - 1);
  const accepted = [], kept = [];
  for (let i = 0; i < n; i++) {
    const d = triggers[i + 1] - triggers[i];
    const ok = d >= acceptWindowS[0] && d <= acceptWindowS[1];
    accepted.push(ok);
    if (ok) kept.push(i);
  }
  const shift = n ? (triggers[1] - triggers[0]) / nGates / 2 : 0;
  const start = Array.from({ length: nGates }, () => new Float64Array(kept.length));
  const stop = Array.from({ length: nGates }, () => new Float64Array(kept.length));
  kept.forEach((i, c) => {
    const width = (triggers[i + 1] - triggers[i]) / nGates;
    for (let g = 0; g < nGates; g++) {
      start[g][c] = triggers[i] - shift + g * width;
      stop[g][c] = start[g][c] + width;
    }
  });
  return { gates: { start, stop }, accepted };
}

/** Gate index per frame, by the time of its centre; -1 when the frame is not gated. */
export function assignFrames(nFrames, frameDurationS, gates) {
  const out = new Int16Array(nFrames).fill(-1);
  const nCycles = nCyclesOf(gates);
  for (let g = 0; g < gates.start.length; g++) {
    for (let c = 0; c < nCycles; c++) {
      const a = gates.start[g][c], b = gates.stop[g][c];
      const first = Math.max(0, Math.floor(a / frameDurationS) - 1);
      for (let i = first; i < nFrames; i++) {
        const t = (i + 0.5) * frameDurationS;
        if (t >= b) break;
        if (t >= a) out[i] = g;
      }
    }
  }
  return out;
}

/** Mean image per cardiac gate, or per cardiac x respiratory bin (cardiac-major). */
export function gatedMean(frames, nFrames, nVox, cardiacGates, nCardiac, respiratoryGates = null, nRespiratory = 1) {
  const nBins = nCardiac * nRespiratory;
  const images = Array.from({ length: nBins }, () => new Float64Array(nVox));
  const framesPerGate = new Int32Array(nBins);
  let used = 0;
  for (let i = 0; i < nFrames; i++) {
    const r = respiratoryGates ? respiratoryGates[i] : 0;
    if (cardiacGates[i] < 0 || r < 0) continue;
    const bin = cardiacGates[i] * nRespiratory + r;
    const image = images[bin], o = i * nVox;
    for (let v = 0; v < nVox; v++) image[v] += frames[o + v];
    framesPerGate[bin]++;
    used++;
  }
  images.forEach((image, bin) => {
    if (framesPerGate[bin] > 0) for (let v = 0; v < nVox; v++) image[v] /= framesPerGate[bin];
  });
  return { images, framesPerGate, fractionUsed: used / nFrames };
}

/** Rate of each gated cycle (per minute): 60 / cycle duration. */
export const cycleRates = (gates) => cycleDurations(gates).map((d) => 60 / d);

/** Scan-mean rate as in the paper: the mean of the per-cycle rates. */
export function meanRatePerMin(gates) {
  const rates = cycleRates(gates);
  return rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : NaN;
}

/**
 * Running mean of the per-cycle rate over nCycles cycles: [{ t, rate }], with t the
 * mean mid-cycle time. A run that spans a gap left by rejected cycles has rate NaN.
 */
export function runningRate(gates, nCycles = RUNNING_MEAN_CYCLES) {
  const d = cycleDurations(gates), first = gates.start[0] ?? [];
  const out = [];
  for (let i = 0; i + nCycles <= d.length; i++) {
    let t = 0, rate = 0, gap = false;
    for (let k = i; k < i + nCycles; k++) {
      t += first[k] + d[k] / 2;
      rate += 60 / d[k];
      if (k > i && first[k] - first[k - 1] > 1.5 * d[k - 1]) gap = true;
    }
    out.push({ t: t / nCycles, rate: gap ? NaN : rate / nCycles });
  }
  return out;
}
