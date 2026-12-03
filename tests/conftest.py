from pathlib import Path

import pytest

from petgate import SCENARIOS, Dataset, simulate

DATA_DIR = Path(__file__).resolve().parents[1] / "web" / "data"


@pytest.fixture(scope="session", params=sorted(SCENARIOS))
def dataset(request: pytest.FixtureRequest) -> Dataset:
    return simulate(SCENARIOS[request.param])
