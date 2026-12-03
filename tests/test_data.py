"""The files in web/data are what both implementations read; keep them reproducible."""

import json

import numpy as np

import petgate as pg
from petgate.cli import run_pipeline, summarise

from .conftest import DATA_DIR


def test_shared_files_match_the_generator(dataset: pg.Dataset) -> None:
    stored = pg.load_dataset(DATA_DIR, dataset.name)
    assert np.array_equal(stored.frames, dataset.frames)
    assert stored.meta == json.loads(json.dumps(dataset.meta))


def test_reference_results_are_current(dataset: pg.Dataset) -> None:
    result = run_pipeline(dataset)
    reference = json.loads((DATA_DIR / f"{dataset.name}.reference.json").read_text())
    assert json.loads(json.dumps(summarise(dataset, result))) == reference


def test_round_trip(tmp_path, dataset: pg.Dataset) -> None:  # type: ignore[no-untyped-def]
    pg.save_dataset(tmp_path, dataset)
    again = pg.load_dataset(tmp_path, dataset.name)
    assert again.frames.dtype == np.uint8 and np.array_equal(again.frames, dataset.frames)
    assert again.meta == json.loads(json.dumps(dataset.meta))
