"""Sterrett et al.'s null: the positions reversed and shifted round in time against the spikes, decoded again, and compared by a Wilcoxon rank-sum test.

As in the authors' code (reference/sid-place-decoding, data_processing.py's decoding_err_multithreadCV with shuffle=True; hypothesis_testing.py):
    - the bins' positions are put in reverse order and shifted round by k bins, k drawn evenly from n // 10 to n - n // 10 - 1 (np.random.randint); the spikes and
      the folds stay. The decoder is trained and scored against the moved positions exactly as against the real ones, which gives 10 fold medians;
    - one shift per session, and the test is ranksums(real fold medians, shuffled fold medians, alternative='less').
**One difference, on purpose:** the authors' np.roll(data_pos[::-1], k) has no axis, so it rolls the (bins x 2) array flattened. An even k shifts the positions by k / 2
bins; an odd k also swaps x and y, putting positions outside the box. Here the positions move along time only (axis 0), by k bins. n_shifts > 1 gives a null
distribution; p_all tests the real fold medians against every shift's.

    out = run(b, tests)                   # the shift, the shuffled fold medians, and the test
"""
import numpy as np
from scipy.stats import ranksums

from . import svm

SEED = 0


def shifts(n_bins, n_shifts=1, seed=SEED):
    """n_shifts shifts (bins), each drawn evenly from n_bins // 10 to n_bins - n_bins // 10 - 1, as the authors' np.random.randint."""
    return np.random.default_rng(seed).integers(n_bins // 10, n_bins - n_bins // 10, n_shifts)


def moved(b, k, reverse=True):
    """b's positions (xy, region) reversed in time (if reverse) and shifted round by k bins along time, against b's spikes."""
    xy, region = (b.xy[::-1], b.region[::-1]) if reverse else (b.xy, b.region)
    return np.roll(xy, k, axis=0), np.roll(region, k)


def run(b, tests, n_shifts=1, seed=SEED, reverse=True, C=svm.C_DEFAULT, real=None):
    """The null for one session: shift (bins), fold_medians (n_shifts x folds), fold_mean, median_err and mean_err (n_shifts), and p: the one-sided rank-sum test of
    the real fold medians (real; computed here if None) against those of the first shift; p_all: against every shift's pooled."""
    if real is None:
        real = svm.summary(svm.fold_errors(b, tests, svm.cross_validate(b, tests, C)))['fold_medians']
    K = shifts(len(b), n_shifts, seed)
    S = []
    for k in K:
        xy, region = moved(b, k, reverse)
        S.append(svm.summary(svm.fold_errors(b, tests, svm.cross_validate(b, tests, C, region=region), xy)))
    folds = np.array([s['fold_medians'] for s in S])
    return dict(shift=K, fold_medians=folds, fold_mean=np.array([s['fold_mean'] for s in S]), median_err=np.array([s['median_err'] for s in S]),
                mean_err=np.array([s['mean_err'] for s in S]), real_fold_medians=np.asarray(real),
                p=float(ranksums(real, folds[0], alternative='less').pvalue), p_all=float(ranksums(real, folds.ravel(), alternative='less').pvalue))
