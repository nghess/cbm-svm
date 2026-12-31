"""The SVM rotation test (rotate.py), on a simulated session that runs up and down the box: no data needed."""
import numpy as np
import pandas as pd
import pytest

from cbmcore import arena
from cbmsvm import data, rotate, svm


def shuttle(n, seed=0, speed_cm=15.0, pause_s=1.0):
    """A nose that runs from one end of the place box to the other and back, pausing at each end, drifting across the box. Returns xy (px) and cbm-rotate-decoder's per-frame
    run arrays: run_out (a run's number while moving, -1 in pauses), direction (PLUS while y grows, MINUS while it falls, SLOW in pauses) and trial (one per crossing pair)."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = arena.PLACE_BOX
    step, pause = speed_cm * arena.PX_PER_CM / data.FPS, int(pause_s * data.FPS)
    xy, run, d, tr = [], [], [], []
    y, go, r, x = y0 + 5, 1, 0, (x0 + x1) / 2
    while len(xy) < n:
        while (go > 0 and y < y1 - 5) or (go < 0 and y > y0 + 5):
            y += go * step
            x = np.clip(x + rng.normal(0, 3), x0 + 5, x1 - 5)
            xy.append((x, y)); run.append(r); d.append(rotate.PLUS if go > 0 else rotate.MINUS); tr.append(r // 2)
        for _ in range(pause):
            xy.append((x, y)); run.append(-1); d.append(rotate.SLOW); tr.append(r // 2)
        go, r = -go, r + 1
    return np.array(xy[:n]), dict(frame_idx=np.arange(n), run_out=np.array(run[:n]), direction=np.array(d[:n]), trial=np.array(tr[:n]))


def cells(xy, direction, relative, n=16, seed=2):
    """Spike counts per frame of n cells with one place field each (SD 4 cm, 25 spikes/sec over 0.5): in the room, or along the run (-y frames rotated 180° about the box's center)."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = arena.PLACE_BOX
    p = xy.copy()
    if relative:
        m = direction == rotate.MINUS
        p[m] = np.column_stack([x0 + x1 - xy[m, 0], y0 + y1 - xy[m, 1]])
    centers = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    d2 = ((p[:, None] - centers[None]) ** 2).sum(-1) / (4 * arena.PX_PER_CM) ** 2
    return rng.poisson((.5 + 25 * np.exp(-d2 / 2)) / data.FPS)


def session(relative, minutes=8):
    n = int(minutes * 60 * data.FPS)
    xy, runs = shuttle(n)
    b = data.build('sim', np.arange(n) * 1000 / data.FPS, *xy.T, cells(xy, runs['direction'], relative), grid='box')
    b.frame_idx = b.frames
    return b, rotate.label_bins(b.frame_idx, runs)


def test_rotating_a_position_rotates_its_region():
    g = data.session_grid(np.random.default_rng(0).uniform([100, 50], [400, 600], (500, 2)))
    xy = np.random.default_rng(1).uniform([g.x_edges[0] + 1e-6, g.y_edges[0] + 1e-6], [g.x_edges[-1] - 1e-6, g.y_edges[-1] - 1e-6], (2000, 2))
    for view in ('not rotated', 'rotated', 'mirrored'):
        assert (g.region(rotate.view_xy(g, xy, view)) == rotate.view_region(g, g.region(xy), view)).all()
    assert (rotate.view_region(g, np.arange(g.n), 'rotated') == np.arange(g.n)[::-1]).all()
    assert np.allclose(rotate.view_xy(g, rotate.view_xy(g, xy, 'rotated'), 'rotated'), xy)


def test_a_bin_is_a_run_bin_only_when_every_frame_is_in_one_run():
    runs = dict(frame_idx=np.arange(12), run_out=np.array([0, 0, 0, 0, 0, -1, 1, 1, 1, 2, 2, 2]),
                direction=np.array([0, 0, 0, 0, 0, 2, 1, 1, 1, 0, 0, 0]), trial=np.array([1] * 6 + [2] * 6))
    lab = rotate.label_bins(np.arange(12).reshape(4, 3), runs)
    assert lab.direction.tolist() == [rotate.PLUS, -1, rotate.MINUS, rotate.PLUS] and lab.trial.tolist() == [1, 1, 2, 2]
    assert rotate.label_bins(np.array([[100, 101, 102]]), runs).direction.tolist() == [-1]          # frames the runs table does not have


def test_the_training_sets_leave_out_the_fold_and_split_the_trials():
    b, lab = session(relative=False, minutes=4)
    test = np.zeros(len(b), bool)
    test[svm.folds(len(b))[3]] = True
    sets, d = rotate.training_sets(lab, test), lab.direction.to_numpy()
    for k, (m, rot) in sets.items():
        assert not (m & test).any() and (d[m] >= 0).all() and rot == k.endswith('_rotated')
    assert (d[sets['plus'][0]] == rotate.PLUS).all() and (d[sets['minus'][0]] == rotate.MINUS).all()
    half = rotate.halves(lab)
    assert set(half[sets['pooled'][0] & (d == rotate.PLUS)]) == {0} and set(half[sets['pooled'][0] & (d == rotate.MINUS)]) == {1}
    assert (sets['pooled_all'][0] == (sets['plus'][0] | sets['minus'][0])).all()
    r = rotate.labels(b, lab, True)
    assert (r[d == rotate.MINUS] == b.grid.n - 1 - b.region[d == rotate.MINUS]).all() and (r[d != rotate.MINUS] == b.region[d != rotate.MINUS]).all()


PAIRS = (('plus', '+y'), ('minus', '-y'), ('plus', '-y'), ('plus', '-y rotated'))


@pytest.mark.parametrize('relative', [False, True])
def test_the_rotation_test_tells_room_and_run_relative_cells_apart(relative):
    b, lab = session(relative)
    T = rotate.real(b, lab, PAIRS, jobs=2)[0].set_index(['train', 'test'])
    assert T.loc[('plus', '+y'), 'err'] < T.loc[('plus', '+y'), 'err0'] - 2 and T.loc[('minus', '-y'), 'err'] < T.loc[('minus', '-y'), 'err0'] - 2
    not_rotated, rotated = T.loc[('plus', '-y'), 'err'], T.loc[('plus', '-y rotated'), 'err']
    assert (rotated < not_rotated - 2) if relative else (not_rotated < rotated - 2)
    assert T.loc[('plus', '-y'), 'err0'] == pytest.approx(T.loc[('plus', '-y rotated'), 'err0'])         # without spikes: the same for a test rotated or not
    assert T.n_bins.min() > 100 and (T.hit <= 1).all()


def test_shifting_moves_only_the_run_bins_and_keeps_the_rates():
    b, lab = session(relative=False, minutes=4)
    X, run = svm.rates(b), lab.direction.to_numpy() >= 0
    Y = rotate.shifted(X, lab, 37)
    assert (Y[~run] == X[~run]).all() and np.allclose(np.sort(Y[run], 0), np.sort(X[run], 0)) and not np.allclose(Y[run], X[run])
    K = rotate.shifts(int(run.sum()))
    least = min(rotate.MIN_SHIFT, run.sum() // 4)                                                         # 1 min, or a quarter of a short session's run bins
    assert len(set(K)) == rotate.N_SHUFFLES and K.min() >= least and K.max() <= run.sum() - least
    T, bins = rotate.shuffles(b, lab, part=0, pairs=PAIRS[:2], jobs=2, n=2)
    assert T.shuffle.tolist() == [0, 0, 1, 1] and np.allclose(T.shift_s[::2], K[:2] * data.BIN_FRAMES / data.FPS)
    assert {'0|plus|+y|bins', '0|plus|+y|decoded', '1|plus|+y|decoded'} <= set(bins) and '1|plus|+y|bins' not in bins


def test_subsets_are_cbm_rotate_decoders_draws():
    assert rotate.sizes(17) == [1, 2, 5, 10, 15] and rotate.sizes(5) == [1, 2]
    assert (rotate.draw(20, 5, 3) == np.sort(np.random.default_rng([7, 3]).permutation(20)[:5])).all()
    assert set(rotate.draw(20, 5, 3)) <= set(rotate.draw(20, 10, 3))                                    # nested
    assert len(rotate.PAIRS) == 32 and ('pooled_rotated', '+y mirrored') not in rotate.PAIRS
