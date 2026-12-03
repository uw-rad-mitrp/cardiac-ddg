"""Method-agreement statistics used in the paper (Bland-Altman, Lin's CCC)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

_Z975 = float(stats.norm.ppf(0.975))


@dataclass(frozen=True)
class Agreement:
    """Bland-Altman summary of paired differences ``a - b``."""

    n: int
    bias: float
    bias_ci: tuple[float, float]
    sd: float
    loa: tuple[float, float]
    loa_lower_ci: tuple[float, float]
    loa_upper_ci: tuple[float, float]
    ccc: float
    ccc_ci: tuple[float, float]
    wilcoxon_p: float


def lin_ccc(a: ArrayLike, b: ArrayLike) -> tuple[float, tuple[float, float]]:
    """Lin's concordance correlation coefficient with a Fisher-z 95% CI (Lin 1989)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = x.size
    mx, my = x.mean(), y.mean()
    sx2, sy2 = x.var(), y.var()
    sxy = ((x - mx) * (y - my)).mean()
    rc = 2 * sxy / (sx2 + sy2 + (mx - my) ** 2)
    r = sxy / math.sqrt(sx2 * sy2)
    u = (mx - my) / (sx2 * sy2) ** 0.25
    var_z = (
        (1 - r**2) * rc**2 / ((1 - rc**2) * r**2)
        + 2 * rc**3 * (1 - rc) * u**2 / (r * (1 - rc**2) ** 2)
        - rc**4 * u**4 / (2 * r**2 * (1 - rc**2) ** 2)
    ) / (n - 2)
    z, half = math.atanh(rc), _Z975 * math.sqrt(var_z)
    return float(rc), (math.tanh(z - half), math.tanh(z + half))


def _exact_loa_ci(dbar: float, s: float, n: int, *, upper: bool) -> tuple[float, float]:
    """Exact 95% CI for one limit of agreement (Carkeet 2015), noncentral t."""
    nc = _Z975 * math.sqrt(n)
    q_lo = float(stats.nct.ppf(0.025, df=n - 1, nc=nc))
    q_hi = float(stats.nct.ppf(0.975, df=n - 1, nc=nc))
    scale = s / math.sqrt(n)
    if upper:
        return float(dbar + scale * q_lo), float(dbar + scale * q_hi)
    return float(dbar - scale * q_hi), float(dbar - scale * q_lo)


def bland_altman(a: ArrayLike, b: ArrayLike) -> Agreement:
    """Bias, 95% limits of agreement with exact CIs, CCC and a Wilcoxon signed-rank test.

    The Wilcoxon test is two-sided and drops zero differences; it is exact when
    there are no ties or zeros and uses the normal approximation otherwise.
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = x - y
    n = d.size
    dbar, s = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, df=n - 1)) * s / math.sqrt(n)
    nz = d[d != 0]
    tied = np.unique(np.abs(nz)).size < nz.size or nz.size < n
    p = stats.wilcoxon(nz, method="approx" if tied else "exact", correction=False).pvalue
    ccc, ccc_ci = lin_ccc(x, y)
    return Agreement(
        n=n,
        bias=dbar,
        bias_ci=(dbar - half, dbar + half),
        sd=s,
        loa=(dbar - _Z975 * s, dbar + _Z975 * s),
        loa_lower_ci=_exact_loa_ci(dbar, s, n, upper=False),
        loa_upper_ci=_exact_loa_ci(dbar, s, n, upper=True),
        ccc=ccc,
        ccc_ci=ccc_ci,
        wilcoxon_p=float(p),
    )
