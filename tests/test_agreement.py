import numpy as np
import pytest
from scipy import stats

import petgate as pg


def test_bland_altman_basic_quantities() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(50, 15, size=29)
    b = a + rng.normal(-1.5, 7.0, size=29)
    res = pg.bland_altman(a, b)
    d = a - b
    assert res.n == 29
    assert res.bias == pytest.approx(d.mean())
    sd = d.std(ddof=1)
    assert res.loa == pytest.approx((d.mean() - 1.96 * sd, d.mean() + 1.96 * sd), rel=1e-4)
    # exact CIs bracket each limit and are wider on the outer side
    lo, hi = res.loa_upper_ci
    assert lo < res.loa[1] < hi and (hi - res.loa[1]) > (res.loa[1] - lo)
    assert res.loa_lower_ci == pytest.approx((2 * res.bias - hi, 2 * res.bias - lo))
    assert res.wilcoxon_p == pytest.approx(stats.wilcoxon(d).pvalue)


def test_ccc_is_one_for_identical_and_penalises_offset() -> None:
    x = np.linspace(20, 80, 25)
    assert pg.lin_ccc(x, x + 1e-12)[0] == pytest.approx(1.0)
    shifted, _ = pg.lin_ccc(x, x + 10)
    assert shifted < 1.0 and np.corrcoef(x, x + 10)[0, 1] == pytest.approx(1.0)
