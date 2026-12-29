"""Sterrett et al.'s decoder: one linear SVM for every pair of regions, a majority vote, and 10 folds taken from 10 blocks of the session.

As in the authors' code (reference/sid-place-decoding, data_processing.py: process_fold, cv_split; Oct 28, 2024), which the methods draft describes:
    - For every pair of regions (i, j) that both have training bins, one SVM is trained on the bins of those two regions only: sklearn's SVC(kernel='linear',
      class_weight='balanced', C=0.1). Trained pair by pair, 'balanced' weighs the two regions of that pair against each other, which SVC's own multiclass mode does
      not do the same way.
    - A tested bin gets one vote from every SVM; the region with the most votes is the decoded one, the lowest region index on a tie (np.argmax), and its center is the
      decoded position. Regions without training bins get no votes.
    - The features are each unit's rate in the bin, in spikes/sec (the count over the bin's duration), not scaled.
    - Folds (cv_split, k_CV=10, n_blocks=10): the bins in time order are cut into 10 blocks of n // 10 bins; fold k tests the k-th tenth of every block and trains on
      every other bin. Each fold's test bins are computed on their own, with the authors' arithmetic, so float rounding can put a bin in two folds' tests or in none
      (a few bins a session). Bins left over at the end, and between the tenths when n // 10 is not a multiple of 10, are never tested.
The session's score is its 10 fold medians (decoding_err.npy there) and their mean.

    tests = folds(len(b))                              # 10 arrays: each fold's test bins
    preds = cross_validate(b, tests)                   # the region decoded in each fold's test bins
    errs = fold_errors(b, tests, preds)                # cm
    summary(errs)                                      # each fold's median error, their mean, and the median and mean over every tested bin
"""
from itertools import combinations

import numpy as np
from sklearn.svm import SVC

from cbmcore import arena

from .data import FPS

N_FOLDS, N_BLOCKS = 10, 10
C_DEFAULT = 0.1


class SVMDecoder:
    """fit(X, region, n_regions) -> self; predict(X) -> region. X: (bins x units) rates. C, class_weight: SVC's for every pair."""

    def __init__(self, C=C_DEFAULT, class_weight='balanced'):
        self.C, self.class_weight = C, class_weight

    def fit(self, X, region, n_regions):
        X, region = np.asarray(X, float), np.asarray(region)
        self.n_regions = n_regions
        self.pairs_, w, b = [], [], []
        for i, j in combinations(np.unique(region[region >= 0]), 2):
            m = (region == i) | (region == j)
            s = SVC(kernel='linear', class_weight=self.class_weight, C=self.C).fit(X[m], (region[m] == i).astype(int))
            self.pairs_.append((i, j))
            w.append(s.coef_[0])
            b.append(s.intercept_[0])
        self.pairs_ = np.array(self.pairs_, int).reshape(-1, 2)
        self.w_, self.b_ = np.array(w).reshape(len(self.pairs_), X.shape[1]), np.array(b)
        return self

    def votes(self, X):
        """(bins x n_regions) votes. SVC.predict of a binary linear SVM is 1 (region i) where X @ coef + intercept > 0."""
        first = (np.asarray(X, float) @ self.w_.T + self.b_) > 0
        V = np.zeros((len(first), self.n_regions))
        np.add.at(V.T, self.pairs_[:, 0], first.T)
        np.add.at(V.T, self.pairs_[:, 1], ~first.T)
        return V

    def predict(self, X):
        return np.argmax(self.votes(X), 1)


def folds(n, n_folds=N_FOLDS, n_blocks=N_BLOCKS):
    """Each fold's test bins (a list of index arrays), as the authors' cv_split(data, k, k_CV=n_folds, n_blocks): n // n_blocks bins a block, fold k the k-th
    1/n_folds of every block, from int((block + k / n_folds) * block_size)."""
    size, out = n // n_blocks, []
    for k in range(n_folds):
        test = np.zeros(n, bool)
        for block in range(n_blocks):
            start = int((block + k / n_folds) * size)
            test[start:start + size // n_folds] = True
        out.append(np.flatnonzero(test))
    return out


def fold_labels(tests, n):
    """Each bin's fold (-1: never tested; the last fold where a bin is in two), for tables."""
    lab = np.full(n, -1)
    for k, i in enumerate(tests):
        lab[i] = k
    return lab


def per_bin(tests, values, n, fill=-1):
    """Per-fold values (aligned with tests) as one array over the bins, as fold_labels."""
    out = np.full(n, fill, dtype=np.result_type(*values, type(fill)))
    for i, v in zip(tests, values):
        out[i] = v
    return out


def rates(b):
    """Each unit's rate in each bin, spikes/sec."""
    return b.counts * FPS / b.frames.shape[1]


def cross_validate(b, tests, C=C_DEFAULT, region=None):
    """The region decoded in each fold's test bins of b (a data.Binned), by the decoder trained on every other bin: a list aligned with tests. region: the regions to
    train on instead of b.region (shuffle.py's)."""
    region = b.region if region is None else region
    X, out = rates(b), []
    for test in tests:
        train = np.ones(len(b), bool)
        train[test] = False
        out.append(SVMDecoder(C).fit(X[train], region[train], b.grid.n).predict(X[test]))
    return out


def fold_errors(b, tests, preds, xy=None):
    """Each fold's errors (cm): from the center of the decoded region to the nose's position in the bin (xy: other positions, px, such as shuffle.py's)."""
    xy = b.xy if xy is None else xy
    return [np.hypot(*(b.grid.centers[p] - xy[i]).T) / arena.PX_PER_CM for i, p in zip(tests, preds)]


def chance(b, tests):
    """A decoder without spikes, for scale (not the authors'): in every fold, the center of the region its training bins visited most, against the nose (cm)."""
    out = []
    for test in tests:
        train = np.ones(len(b), bool)
        train[test] = False
        out.append(np.hypot(*(b.grid.centers[np.bincount(b.region[train], minlength=b.grid.n).argmax()] - b.xy[test]).T) / arena.PX_PER_CM)
    return out


def summary(errs):
    """fold_medians: each fold's median error (cm; the authors' 10 numbers), fold_mean: their mean (the authors' session score), median_err and mean_err over every
    fold's errors together."""
    m = np.array([np.median(e) for e in errs])
    allerr = np.concatenate(errs)
    return dict(fold_medians=m, fold_mean=float(m.mean()), median_err=float(np.median(allerr)), mean_err=float(allerr.mean()))
