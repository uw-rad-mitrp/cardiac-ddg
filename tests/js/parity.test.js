// The JavaScript pipeline must reproduce the Python reference results on the shared data.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

import { decodeDataset } from "../../web/js/dataset.js";
import { assignFrames, ecgGates, extremaGates, gatedMean, meanRatePerMin } from "../../web/js/gating.js";
import { extractTriggers, frameTime } from "../../web/js/pipeline.js";

const DATA = new URL("../../web/data/", import.meta.url);
const index = JSON.parse(await readFile(new URL("index.json", DATA), "utf-8"));
const N_GATES = { cardiac: 8, respiratory: 4 };

for (const { name } of index) {
  test(`${name}: JavaScript matches the Python reference`, async () => {
    const { meta, frames: data, shape } = decodeDataset(
      JSON.parse(await readFile(new URL(`${name}.json`, DATA), "utf-8")),
    );
    const ref = JSON.parse(await readFile(new URL(`${name}.reference.json`, DATA), "utf-8"));
    assert.equal(data.length, shape[0] * shape[1] * shape[2]);
    const nVox = shape[1] * shape[2];
    const frameCounts = (gates, nGates) => Array.from(
      gatedMean(data, shape[0], nVox, assignFrames(shape[0], meta.frame_duration_s, gates), nGates).framesPerGate,
    );

    const result = extractTriggers(data, shape, meta.frame_duration_s, { smoothFwhmPx: meta.smooth_fwhm_px });
    assert.equal(result.selected.length, ref.n_selected_voxels);
    result.dominantHz.slice(0, 4).forEach((f, k) => assert.ok(Math.abs(f - ref.dominant_hz[k]) < 1e-6));

    for (const label of ["cardiac", "respiratory"]) {
      const signal = result[label];
      assert.equal(signal.component, ref[label].component, `${label} component`);
      assert.deepEqual(signal.minima, ref[label].minima, `${label} minima`);
      assert.deepEqual(signal.maxima, ref[label].maxima, `${label} maxima`);
      const gates = extremaGates(
        frameTime(signal.minima, result.fs), frameTime(signal.maxima, result.fs), N_GATES[label],
      );
      assert.equal(gates.start[0].length, ref[label].n_cycles);
      assert.ok(Math.abs(meanRatePerMin(gates) - ref[label].mean_rate_per_min) < 1e-3);
      assert.deepEqual(frameCounts(gates, N_GATES[label]), ref[label].frames_per_gate, `${label} frames per gate`);
    }

    const { gates, accepted } = ecgGates(meta.ecg_triggers_s, 8, meta.ecg_accept_window_s);
    const kept = accepted.filter(Boolean).length;
    assert.equal(kept, ref.ecg.n_cycles_accepted);
    assert.ok(Math.abs(100 * (1 - kept / accepted.length) - ref.ecg.pct_cycles_rejected) < 0.01);
    assert.ok(Math.abs(meanRatePerMin(gates) - ref.ecg.mean_rate_per_min) < 1e-3);
    assert.deepEqual(frameCounts(gates, 8), ref.ecg.frames_per_gate);
  });
}
