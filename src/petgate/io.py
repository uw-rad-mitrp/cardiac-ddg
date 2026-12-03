"""Shared dataset format: one JSON file per dataset.

``<name>.json`` holds the metadata (frame duration, trigger times, generator
settings) and the frames themselves under ``frames_b64``: the C-ordered
``uint8`` array with time on axis 0, base64-encoded (RFC 4648). JSON and base64
are read natively by Python and by every browser, and any static host serves
them, so the library and the website read exactly the same file.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FRAMES_KEY = "frames_b64"


@dataclass(frozen=True)
class Dataset:
    name: str
    frames: NDArray[np.uint8]
    meta: dict[str, Any]

    @property
    def frame_duration_s(self) -> float:
        return float(self.meta["frame_duration_s"])

    @property
    def ecg_triggers_s(self) -> NDArray[np.float64]:
        return np.asarray(self.meta["ecg_triggers_s"], dtype=np.float64)

    @property
    def ecg_accept_window_s(self) -> tuple[float, float]:
        lo, hi = self.meta["ecg_accept_window_s"]
        return float(lo), float(hi)

    @property
    def smooth_fwhm_px(self) -> float:
        return float(self.meta["smooth_fwhm_px"])

    @property
    def true_r_waves_s(self) -> NDArray[np.float64]:
        return np.asarray(self.meta["true_r_waves_s"], dtype=np.float64)


def save_dataset(directory: Path | str, dataset: Dataset) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frames = np.ascontiguousarray(dataset.frames, dtype=np.uint8)
    document = {**dataset.meta, FRAMES_KEY: base64.b64encode(frames.tobytes()).decode("ascii")}
    (directory / f"{dataset.name}.json").write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8"
    )


def load_dataset(directory: Path | str, name: str) -> Dataset:
    document = json.loads((Path(directory) / f"{name}.json").read_text(encoding="utf-8"))
    if document.get("dtype") != "uint8":
        raise ValueError(f"{name}: expected uint8 frames, found {document.get('dtype')!r}")
    raw = base64.b64decode(document.pop(FRAMES_KEY), validate=True)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(document["shape"]).copy()
    return Dataset(name, frames, document)
