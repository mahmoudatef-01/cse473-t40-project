"""Shared statistics helpers for the tables (mean +/- std over seeds, steps to 90%, real difference)."""
import math

import numpy as np

from src.run_logger import steps_to_fraction


def mean_std(values, ddof: int = 1):
    """Mean and sample standard deviation (ddof=1); std is 0.0 for a single value, NaN pair if empty."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return float("nan"), float("nan")
    return float(np.mean(v)), (float(np.std(v, ddof=ddof)) if len(v) > ddof else 0.0)


def is_real_difference(mean_a: float, std_a: float, mean_b: float, std_b: float) -> bool:
    """Project rule: a difference counts only if it is larger than the spread between seeds."""
    return abs(mean_a - mean_b) > max(std_a, std_b)


def steps_to_90_against(histories, ref_acc: float = None, frac: float = 0.9):
    """Steps to reach frac * ref_acc for each run's val_history.

    ref_acc defaults to the best VAL accuracy over ALL the given histories, i.e. for the optimiser
    study pass the three seed histories of one optimiser setting: every seed is measured against that
    optimiser's best VAL accuracy. Entries are None when the threshold is never reached.
    """
    if ref_acc is None:
        ref_acc = max((h["val_acc"] for hist in histories for h in hist), default=None)
    if ref_acc is None:
        return [None] * len(histories)
    return [steps_to_fraction(hist, frac, ref_acc) for hist in histories]


def fmt_mean_std(mean: float, std: float, digits: int = 2) -> str:
    if math.isnan(mean):
        return ""
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
