"""Sterrett et al.'s SVM decoder, trained on runs in one direction along the box and tested on the other, with their positions as they are, rotated 180° or mirrored
(the user, Dec 31, 2026): cbm-rotate-decoder's test with the SVM, to replicate its notebooks.

Everything is as in svm.py (the authors' decoder, regions, time bins and folds) but for one thing, the split by run direction:
    - **Runs are cbm-rotate-decoder's** (the user's choice, Dec 31, 2026): a time bin is a +y or a -y bin when every one of its frames is in one of the runs its decoders use
      (`run_out` in its E:/<experiment>/output/rotate_decoder_runs/<mouse>/<session>/frames.npz: at least 0.3 s of search frames in which the body moves at >= 2 cm/s the same way
      along the box, without the nose's long gaps). Read from that table, not computed again (no code is imported across cbm projects). Other bins are neither, and no decoder
      trains or is tested on them; they still count for the folds.
    - **Folds are the authors'** (svm.folds: 10 blocks x 10 folds over all of the session's search bins in time order). A decoder trains on its bins outside the fold and is
      tested on the fold's bins of the tested direction.
    - **Training sets and tests are cbm-rotate-decoder's** (its crossrun.TRAIN and TESTS): +y bins; -y bins; pooled with as much data as one direction (+y from half the trials,
      -y from the other half: the same halves, rng 1), with the -y bins as they are or rotated 180°; and pooled with every bin, as they are or rotated. Tested on +y or -y bins,
      not rotated, rotated 180° about the grid's center, or mirrored in y (the control: the distance along the box reversed, the side kept).
    - The grid is the authors' 12 x 5 regions over each session's clipped range; rotating about its own center takes each region onto a region (`view_region`).
    - **The score** of a pair is the error from the center of the decoded region to the nose, in cm, over every tested bin: its mean (`err`, as cbm-rotate-decoder), its median
      (`med`) and the mean of the 10 fold medians (`fold_mean`, the authors' session score); `hit`: the share of bins decoded to the nose's own region. **Without spikes**
      (`err0`, `med0`, `hit0`): the region the tested direction's training bins visit most, the SVM's counterpart of cbm-rotate-decoder's decoder without spikes, whose prior comes
      from the tested runs. The same for a test rotated or mirrored, as there.
    - **The null shifts the spikes** (the user's choice, Dec 31, 2026; as cbm-rotate-decoder's shuffle.py, not the authors' reversed positions): all units' counts move together by
      k bins round the end, among the run bins in time order, at least 1 min either way; the positions, runs and folds stay. N_SHUFFLES shifts drawn once per session (rng 5), in
      parts of PER_PART. The decoders trained on +y and on -y bins are trained again and tested on every test.
    - **Subsets of units** (cbm-rotate-decoder nb3): cbm-rotate-decoder's sizes, draws (10, rng [7, k]) and pairs.

    b = data.load(sess, region)                       # the authors' bins
    lab = directions(sess, b)                          # each bin's run direction and trial
    T, P = real(b, lab, jobs=4)                        # one row per pair, and each tested bin's decoded region
    T, P = shuffles(b, lab, part=0, jobs=4)            # shuffles 0-9
    T = subsets(b, lab, size=5, jobs=4)
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cbmcore import arena
from cbmcore.outputs import output_root

from . import svm
from .data import BIN_FRAMES, FPS

NAME = 'svm_rotate'                         # E:/<experiment>/output/<NAME>/
RUNS = 'rotate_decoder_runs'                # cbm-rotate-decoder's runs, read from its table
PLUS, MINUS, SLOW = 0, 1, 2                 # cbm-rotate-decoder's run directions (frames.npz 'direction')
TRAIN = ('plus', 'minus', 'pooled', 'pooled_rotated', 'pooled_all', 'pooled_all_rotated')
TESTS = {'+y': (PLUS, 'not rotated'), '-y': (MINUS, 'not rotated'), '+y rotated': (PLUS, 'rotated'), '-y rotated': (MINUS, 'rotated'),
         '+y mirrored': (PLUS, 'mirrored'), '-y mirrored': (MINUS, 'mirrored')}
PAIRS = tuple((k, t) for k in TRAIN for t in TESTS if not (k.endswith('_rotated') and 'mirrored' in t))      # as cbm-rotate-decoder's crossrun.PAIRS
HALF_SEED = 1                               # the trial halves of the pooled sets (cbm-rotate-decoder's)
N_SHUFFLES, SHUFFLE_SEED, PER_PART = 100, 5, 10
N_PARTS = N_SHUFFLES // PER_PART
MIN_SHIFT = int(round(60 * FPS / BIN_FRAMES))                   # bins: 1 min
SHUFFLE_TRAIN = ('plus', 'minus')
SHUFFLE_PAIRS = tuple((k, t) for k in SHUFFLE_TRAIN for t in TESTS)
N_DRAWS, SUBSET_SEED = 10, 7
SUBSET_TRAIN = ('plus', 'minus')
SUBSET_PAIRS = (('plus', '+y'), ('minus', '-y'), ('plus', '-y'), ('plus', '-y rotated'), ('plus', '-y mirrored'))
MIN_UNITS = 5                               # cbm-rotate-decoder's: a session is decoded with at least this many units in a region


# --- runs -----------------------------------------------------------------------------------------------------------------------------------------------

def runs_file(sess):
    return output_root(sess.experiment) / RUNS / sess.mouse / sess.session / 'frames.npz'


def label_bins(frame_idx, runs):
    """Each bin's run direction (PLUS, MINUS; -1 unless every frame is in one run) and trial (its first frame's). frame_idx: (bins x frames) events.csv's frame_idx;
    runs: a mapping with cbm-rotate-decoder's per-frame arrays frame_idx, run_out, direction and trial."""
    at = pd.Series(np.arange(len(runs['frame_idx'])), np.asarray(runs['frame_idx']))
    i = at.reindex(np.asarray(frame_idx).ravel()).to_numpy()
    ok = ~np.isnan(i)
    get = lambda k, fill: np.where(ok, np.asarray(runs[k])[np.where(ok, i, 0).astype(int)], fill).reshape(np.shape(frame_idx))
    run, d, tr = get('run_out', -1), get('direction', SLOW), get('trial', -1)
    whole = (run >= 0).all(1) & (run == run[:, :1]).all(1) & (d == d[:, :1]).all(1) & (d[:, 0] != SLOW)
    return pd.DataFrame(dict(direction=np.where(whole, d[:, 0], -1), trial=tr[:, 0]))


def directions(sess, b):
    """label_bins for a session loaded with data.load, from cbm-rotate-decoder's frames.npz."""
    with np.load(runs_file(sess)) as z:
        return label_bins(b.frame_idx, {k: z[k] for k in ('frame_idx', 'run_out', 'direction', 'trial')})


# --- rotating and mirroring -------------------------------------------------------------------------------------------------------------------------------

def view_xy(grid, xy, view):
    """Positions (px) seen as `view`: rotated 180° about the grid's center, or mirrored in y (along the box) with x kept."""
    xy = np.array(xy, float, copy=True).reshape(-1, 2)
    sx, sy = grid.x_edges[0] + grid.x_edges[-1], grid.y_edges[0] + grid.y_edges[-1]
    if view == 'rotated':
        xy[:, 0], xy[:, 1] = sx - xy[:, 0], sy - xy[:, 1]
    elif view == 'mirrored':
        xy[:, 1] = sy - xy[:, 1]
    return xy


def view_region(grid, region, view):
    """The region each region becomes (flat index ix * ny + iy)."""
    region = np.asarray(region)
    ix, iy = np.divmod(region, grid.ny)
    if view == 'rotated':
        return (grid.nx - 1 - ix) * grid.ny + (grid.ny - 1 - iy)
    if view == 'mirrored':
        return ix * grid.ny + (grid.ny - 1 - iy)
    return region


# --- training sets ----------------------------------------------------------------------------------------------------------------------------------------

def halves(lab):
    """Each bin's half (0, 1) of the trials that have run bins, for the pooled sets: cbm-rotate-decoder's rng and rule."""
    trials = np.unique(lab.trial[lab.direction >= 0])
    return pd.Series(np.random.default_rng(HALF_SEED).permutation(len(trials)) % 2, trials).reindex(lab.trial).fillna(0).to_numpy(int)


def training_sets(lab, test, half=None):
    """{training set: (bins, -y bins rotated?)} for one fold. test: the fold's test bins (bool)."""
    d = lab.direction.to_numpy()
    half = halves(lab) if half is None else half
    base = (d >= 0) & ~test
    plus, minus = base & (d == PLUS), base & (d == MINUS)
    matched = (plus & (half == 0)) | (minus & (half == 1))
    return dict(plus=(plus, False), minus=(minus, False), pooled=(matched, False), pooled_rotated=(matched, True), pooled_all=(base, False), pooled_all_rotated=(base, True))


def labels(b, lab, rotate_minus):
    """The regions a decoder trains on: the nose's, with the -y bins' rotated 180° in a rotated training set."""
    r = b.region.copy()
    if rotate_minus:
        m = lab.direction.to_numpy() == MINUS
        r[m] = view_region(b.grid, r[m], 'rotated')
    return r


# --- one fold ---------------------------------------------------------------------------------------------------------------------------------------------

def _fold(X, b, lab, test, half, pairs, C):
    """Fit the decoders that `pairs` need on one fold and decode its test bins: {(train, test): (bins, decoded region, region without spikes)}."""
    sets, d = training_sets(lab, test, half), lab.direction.to_numpy()
    fits = {}
    for k in dict.fromkeys(k for k, _ in pairs):
        m, rot = sets[k]
        r = labels(b, lab, rot)
        fits[k] = svm.SVMDecoder(C).fit(X[m], r[m], b.grid.n) if len(np.unique(r[m])) > 1 else None
    out = {}
    for k, t in pairs:
        direction, view = TESTS[t]
        i = np.flatnonzero(test & (d == direction))
        trained = sets['plus' if direction == PLUS else 'minus'][0]                    # without spikes: the tested direction's most visited region
        mode = np.bincount(b.region[trained], minlength=b.grid.n).argmax() if trained.any() else -1
        pred = fits[k].predict(X[i]) if fits[k] is not None and len(i) else np.full(len(i), -1)
        out[(k, t)] = (i, pred, view_region(b.grid, np.full(len(i), mode), view))
    return out


def _decode(X, b, lab, pairs, C, jobs, tests=None):
    """Every fold, in parallel: {(train, test): [(bins, decoded, without spikes) per fold]}."""
    tests = svm.folds(len(b)) if tests is None else tests
    half = halves(lab)
    masks = []
    for t in tests:
        m = np.zeros(len(b), bool)
        m[t] = True
        masks.append(m)
    res = Parallel(n_jobs=jobs)(delayed(_fold)(X, b, lab, m, half, pairs, C) for m in masks)
    return {p: [r[p] for r in res] for p in pairs}


def _score(b, folds, view):
    """One pair's scores over its folds."""
    tested = [(i, p, p0) for i, p, p0 in folds if len(i)]
    if not tested:
        return dict(n_bins=0)
    i, pred, pred0 = (np.concatenate(a) for a in zip(*tested))
    truth = view_xy(b.grid, b.xy[i], view)
    region = view_region(b.grid, b.region[i], view)
    err = lambda p: np.hypot(*(b.grid.centers[p] - truth).T) / arena.PX_PER_CM
    e, e0 = err(pred), err(pred0)
    fold_med = [np.median(np.hypot(*(b.grid.centers[p] - view_xy(b.grid, b.xy[j], view)).T) / arena.PX_PER_CM) for j, p, _ in tested]
    return dict(n_bins=len(i), err=e.mean(), med=np.median(e), fold_mean=float(np.mean(fold_med)), hit=np.mean(pred == region),
                err0=e0.mean(), med0=np.median(e0), hit0=np.mean(pred0 == region))


def _table(b, decoded):
    return pd.DataFrame([dict(train=k, test=t, **_score(b, f, TESTS[t][1])) for (k, t), f in decoded.items()])


def _bins(decoded):
    """Each pair's tested bins and decoded regions, folds in order: {'<train>|<test>|bins': ..., '|decoded': ..., '|fold': ...} for an npz."""
    out = {}
    for (k, t), f in decoded.items():
        out[f'{k}|{t}|bins'] = np.concatenate([i for i, _, _ in f]).astype(np.int32)
        out[f'{k}|{t}|decoded'] = np.concatenate([p for _, p, _ in f]).astype(np.int16)
        out[f'{k}|{t}|fold'] = np.concatenate([np.full(len(i), n) for n, (i, _, _) in enumerate(f)]).astype(np.int8)
    return out


# --- the parts of a session -------------------------------------------------------------------------------------------------------------------------------

def real(b, lab, pairs=PAIRS, C=svm.C_DEFAULT, jobs=1):
    """The real spikes: one row per pair, and each pair's tested bins and decoded regions (_bins)."""
    decoded = _decode(svm.rates(b), b, lab, pairs, C, jobs)
    return _table(b, decoded), _bins(decoded)


def shifts(n_bins, n=N_SHUFFLES, seed=SHUFFLE_SEED, least=MIN_SHIFT):
    """n different shifts (bins of the runs), at least `least` from no shift either way: cbm-rotate-decoder's shuffle.shifts, in bins."""
    least = min(least, n_bins // 4)
    return np.random.default_rng(seed).choice(np.arange(least, n_bins - least + 1), n, replace=False)


def shifted(X, lab, k):
    """X with every unit's rates moved k bins round the end, among the run bins in time order (the bins the decoders use)."""
    i = np.flatnonzero(lab.direction.to_numpy() >= 0)
    Y = X.copy()
    Y[i] = np.roll(X[i], k, 0)
    return Y


def shuffles(b, lab, part, pairs=SHUFFLE_PAIRS, C=svm.C_DEFAULT, jobs=1, n=PER_PART):
    """Shuffles part * PER_PART to part * PER_PART + n - 1 of the session's N_SHUFFLES: one row per shuffle and pair (shuffle, shift_s), and each one's decoded regions."""
    X = svm.rates(b)
    K = shifts(int((lab.direction >= 0).sum()))
    rows, bins = [], {}
    for s in range(part * PER_PART, min(part * PER_PART + n, N_SHUFFLES)):
        decoded = _decode(shifted(X, lab, K[s]), b, lab, pairs, C, jobs)
        rows.append(_table(b, decoded).assign(shuffle=s, shift_s=K[s] * BIN_FRAMES / FPS))
        bins.update({f'{s}|{key}': v for key, v in _bins(decoded).items() if key.endswith('decoded') or s == part * PER_PART})
    return pd.concat(rows, ignore_index=True), bins


def sizes(n_units):
    """cbm-rotate-decoder's subset sizes (1 is every unit alone)."""
    return [n for n in (1, 2, *range(5, n_units, 5)) if n < n_units]


def draw(n_units, size, k):
    """cbm-rotate-decoder's draws: k of `size` units, nested for the same k; for size 1, unit k."""
    return np.array([k]) if size == 1 else np.sort(np.random.default_rng([SUBSET_SEED, k]).permutation(n_units)[:size])


def subsets(b, lab, size, pairs=SUBSET_PAIRS, C=svm.C_DEFAULT, jobs=1):
    """Every draw of one size: one row per draw and pair (size, draw, unit_ids)."""
    X, n, rows = svm.rates(b), b.counts.shape[1], []
    for k in range(n if size == 1 else N_DRAWS):
        u = draw(n, size, k)
        T = _table(b, _decode(X[:, u], b, lab, pairs, C, jobs))
        rows.append(T.assign(size=size, draw=k, unit_ids=' '.join(map(str, b.units.cluster_id.to_numpy()[u]))))
    return pd.concat(rows, ignore_index=True)
