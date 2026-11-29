"""Shared parsing + metric helpers for the revision re-analysis.

Parser variants (all applied to the stored `raw` model output):
  strict_p1     : explicit "Rating: N" only
  p1_then_p2    : explicit, else first standalone 1-5   (main text-rich runs)
  bracket_then_p1 : bracket-aware "Rating: [N]", then p1, no p2
                    (final masked-condition rule; rejects numbered-list digits)
  bracket       : bracket-aware "Rating: [N]", then p1, then p2 (lenient legacy)
  conservative  : bracket, then p1, then p2 only if exactly one distinct 1-5
"""
import re
import numpy as np
import pandas as pd
from scipy import stats

P1 = re.compile(r"(?i)\brating\b\s*[:=]?\s*([1-5])(?:\.0)?(?![\d])")
BR = re.compile(r"(?i)\brating\b\s*[:=]?\s*[\[\(]\s*([1-5])\s*[\]\)]")
P2 = re.compile(r"(?<![\d.])([1-5])(?![\d])")


def _first_digit(txt):
    m = P2.search(txt)
    return int(m.group(1)) if m else None


def parse(txt, mode):
    if not isinstance(txt, str):
        return None
    if mode == "strict_p1":
        m = P1.search(txt)
        return int(m.group(1)) if m else None
    if mode == "p1_then_p2":
        m = P1.search(txt)
        if m:
            return int(m.group(1))
        return _first_digit(txt)
    if mode == "bracket_then_p1":
        m = BR.search(txt)
        if m:
            return int(m.group(1))
        m = P1.search(txt)
        return int(m.group(1)) if m else None
    if mode == "bracket":
        m = BR.search(txt)
        if m:
            return int(m.group(1))
        m = P1.search(txt)
        if m:
            return int(m.group(1))
        return _first_digit(txt)
    if mode == "conservative":
        m = BR.search(txt)
        if m:
            return int(m.group(1))
        m = P1.search(txt)
        if m:
            return int(m.group(1))
        digits = {int(x) for x in P2.findall(txt)}
        return digits.pop() if len(digits) == 1 else None
    raise ValueError(mode)


def failure_reason(txt):
    """Why a strict-P1 parse failed: no 1-5 digit, bracket-only, or other digit present."""
    if not isinstance(txt, str):
        return "empty"
    if BR.search(txt):
        return "bracket_only"
    if P1.search(txt):
        return "ok"
    digits = {int(x) for x in P2.findall(txt)}
    if not digits:
        return "no_digit"
    return "other_digit"


def metrics(true, pred):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = ~np.isnan(pred)
    t, p = true[ok], pred[ok]
    if len(t) == 0:
        return dict(n=0, mae=np.nan, rmse=np.nan, rho=np.nan, r=np.nan,
                    bias=np.nan, exact=np.nan, share34=np.nan)
    err = p - t
    return dict(
        n=int(len(t)),
        mae=float(np.mean(np.abs(err))),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        rho=float(stats.spearmanr(t, p).statistic) if len(t) > 2 else np.nan,
        r=float(np.corrcoef(t, p)[0, 1]) if len(t) > 2 else np.nan,
        bias=float(np.mean(err)),
        exact=float(np.mean(p == t)),
        share34=float(np.mean((p >= 3) & (p <= 4))),
    )


def boot_ci(x, n_boot=5000, alpha=0.05, seed=42):
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_rank_biserial(diff):
    """Matched-pairs rank-biserial: (T+ - T-)/(T+ + T-), zeros dropped."""
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    ranks = stats.rankdata(np.abs(d))
    tp = ranks[d > 0].sum()
    tm = ranks[d < 0].sum()
    return float((tp - tm) / (tp + tm))
