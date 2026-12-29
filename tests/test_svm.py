"""cbm-svm's tests, on a simulated session: no data needed."""
from pathlib import Path

import numpy as np
import pytest

from cbmcore import arena, epochs
from cbmsvm import data, shuffle, svm


def walk(n, seed=0, speed_cm=10.0):
    """A nose that wanders through the place box at speed_cm, turning smoothly and bouncing off the walls (px per video frame)."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = arena.PLACE_BOX
    step = speed_cm * arena.PX_PER_CM / data.FPS
    xy, a = np.zeros((n, 2)), np.cumsum(rng.normal(0, .25, n))
    p = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    for i in range(n):
        q = p + step * np.array([np.cos(a[i]), np.sin(a[i])])
        if not (x0 < q[0] < x1):
            a[i:] += np.pi - 2 * a[i]
        if not (y0 < q[1] < y1):
            a[i:] -= 2 * a[i]
        p = np.clip(p + step * np.array([np.cos(a[i]), np.sin(a[i])]), [x0 + 1, y0 + 1], [x1 - 1, y1 - 1])
        xy[i] = p
    return xy


@pytest.fixture(scope='module')
def session():
    """12 min at 30 frames/sec; 20 simulated cells, each with one place field (SD 4 cm) at 20 spikes/sec over 0.5 spikes/sec."""
    n, rng = int(12 * 60 * data.FPS), np.random.default_rng(1)
    t_ms = np.arange(n) * 1000 / data.FPS
    xy = walk(n)
    (x0, x1), (y0, y1) = arena.PLACE_BOX
    centers = np.column_stack([rng.uniform(x0, x1, 20), rng.uniform(y0, y1, 20)])
    d2 = ((xy[:, None] - centers[None]) ** 2).sum(-1) / (4 * arena.PX_PER_CM) ** 2
    rate = .5 + 20 * np.exp(-d2 / 2)
    counts = rng.poisson(rate / data.FPS)
    return t_ms, xy, counts


def test_the_session_grid_is_12_by_5_over_the_clipped_range(session):
    t_ms, xy, counts = session
    b = data.build('sim', t_ms, *xy.T, counts)
    raw = xy[b.frames].mean(1)
    assert np.allclose(b.grid.x_edges[[0, -1]], np.percentile(raw[:, 0], [.5, 99.5])) and np.allclose(b.grid.y_edges[[0, -1]], np.percentile(raw[:, 1], [.5, 99.5]))
    assert (b.region >= 0).all() and (b.xy[:, 0] <= b.grid.x_edges[-1]).all() and (b.grid.nx, b.grid.ny) == (5, 12)
    assert data.build('sim', t_ms, *xy.T, counts, grid='box').grid is data.GRID


def test_the_grid_is_12_by_5_over_the_place_box():
    g = data.GRID
    assert (g.nx, g.ny, g.n) == (5, 12, 60)
    (x0, x1), (y0, y1) = arena.PLACE_BOX
    assert g.region(np.array([[x0, y0], [x1, y1], [x0 - 1, y0], [np.nan, y0]])).tolist() == [0, 59, -1, -1]
    assert np.allclose(g.centers[g.region(g.centers)], g.centers)
    assert np.allclose(np.diff(g.y_edges), (y1 - y0) / 12) and np.allclose(np.diff(g.x_edges), (x1 - x0) / 5)


def test_a_time_bin_is_six_whole_frames_of_one_stretch():
    t = np.arange(40) * 1000 / data.FPS
    t[25:] += 500                                       # a gap of 0.5 s after frame 24
    keep = np.ones(40, bool)
    keep[9] = False                                     # one frame left out
    f = data.time_bins(t, keep)
    assert f.shape[1] == 6 and data.BIN_FRAMES * 1000 / data.FPS == 200
    assert f.tolist() == [[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21], [25, 26, 27, 28, 29, 30], [31, 32, 33, 34, 35, 36]]


def test_every_frame_of_a_bin_must_be_search_moving_and_tracked(session):
    t_ms, xy, counts = session
    epoch = np.full(len(t_ms), epochs.SEARCH)
    epoch[100:200] = epochs.SEARCH + 1                  # another epoch
    gap = np.zeros(len(t_ms), int)
    gap[300:310] = 10                                   # the nose lost for 10 frames
    x, y = xy.T.copy()
    x[400:406] = np.nan
    b = data.build('sim', t_ms, x, y, counts, epoch=epoch, gap=gap, grid='box')
    used = np.zeros(len(t_ms), bool)
    used[b.frames.ravel()] = True
    assert not used[100:200].any() and not used[300:310].any() and not used[400:406].any()
    assert len(b) > .9 * len(t_ms) / 6 * .9
    still = data.build('sim', t_ms, np.full(len(t_ms), 500.), np.full(len(t_ms), 900.), counts, min_speed=data.MIN_SPEED, grid='box')
    assert len(still) == 0 and len(data.build('sim', t_ms, np.full(len(t_ms), 500.), np.full(len(t_ms), 900.), counts, grid='box')) == len(t_ms) // 6
    assert np.array_equal(b.counts, counts[b.frames].sum(1)) and np.allclose(b.xy, xy[b.frames].mean(1))


def cv_split(data, k, k_CV=2, n_blocks=10):
    """The authors' cv_split (reference/sid-place-decoding/data_processing.py), copied as it is."""
    block_size = len(data)//n_blocks
    mask_test = [False for _ in data]
    for block in range(n_blocks):
        i_start = int((block + k/k_CV)*block_size)
        i_stop = int(i_start + block_size//k_CV)
        mask_test[i_start:i_stop] = [True for _ in range(block_size//k_CV)]
    mask_train = [not a for a in mask_test]
    return data[mask_train], data[mask_test]


@pytest.mark.parametrize('n', [1000, 4387, 12345])
def test_folds_are_the_authors_cv_split(n):
    tests = svm.folds(n)
    for k in range(10):
        _, test = cv_split(np.arange(n), k, 10)
        assert np.array_equal(tests[k], test)
    assert (svm.fold_labels(tests, n)[10 * (n // 10):] == -1).all()


def test_the_decoder_finds_simulated_place_cells_and_beats_the_null(session):
    t_ms, xy, counts = session
    b = data.build('sim', t_ms, *xy.T, counts)
    tests = svm.folds(len(b))
    preds = svm.cross_validate(b, tests)
    assert [len(p) for p in preds] == [len(t) for t in tests]
    s = svm.summary(svm.fold_errors(b, tests, preds))
    base = np.median(np.concatenate(svm.chance(b, tests)))
    null = shuffle.run(b, tests, n_shifts=2, real=s['fold_medians'])
    assert s['fold_mean'] < .5 * base and s['fold_mean'] < .5 * null['fold_mean'].min()
    assert null['p'] < .001 and null['fold_medians'].shape == (2, 10)
    assert abs(null['fold_mean'].mean() - base) < .3 * base                    # shifted positions decode about as well as no spikes


def test_the_null_reverses_and_shifts_the_positions(session):
    t_ms, xy, counts = session
    b = data.build('sim', t_ms, *xy.T, counts)
    k = shuffle.shifts(len(b), 1000)
    assert k.min() >= len(b) // 10 and k.max() < len(b) - len(b) // 10
    for odd in (5, 6):                                                        # the authors' axis-less roll would swap x and y at an odd shift; this one never does
        xy2, r2 = shuffle.moved(b, odd)
        assert np.allclose(xy2[odd], b.xy[-1]) and r2[odd] == b.region[-1] and np.array_equal(np.sort(r2), np.sort(b.region))
        assert np.allclose(np.sort(xy2[:, 0]), np.sort(b.xy[:, 0]))


def test_the_votes_are_the_authors_pairwise_svcs():
    """One SVC(kernel='linear', class_weight='balanced', C=0.1) per pair of regions, trained on those two only, a vote each (the authors' process_fold): the fast
    tally here must give their votes. Region 3 has no training bins and gets no votes."""
    from sklearn.svm import SVC
    rng = np.random.default_rng(2)
    region = rng.choice([0, 1, 2, 4], 400, p=[.4, .3, .2, .1])
    X = rng.poisson(1 + 3 * (region[:, None] == np.arange(5)), (400, 5)) * 5.0
    dec = svm.SVMDecoder().fit(X, region, 5)
    test = rng.poisson(2, (300, 5)) * 5.0
    votes = np.zeros((300, 5))
    for i in range(5):
        for j in range(i + 1, 5):
            m = (region == i) | (region == j)
            if (region == i).any() and (region == j).any():
                p = SVC(kernel='linear', class_weight='balanced', C=0.1).fit(X[m], (region[m] == i).astype(int)).predict(test)
                votes[:, i] += p
                votes[:, j] += 1 - p
    assert np.array_equal(dec.votes(test), votes) and np.array_equal(dec.predict(test), np.argmax(votes, 1))
    assert len(dec.pairs_) == 6 and (votes[:, 3] == 0).all()


def test_slides_is_cbm_qcs():
    """slides.py is an exact copy of cbm-qc's, the master: change it there, then copy it here."""
    here = Path(__file__).resolve().parents[1]
    master = here.parent / 'cbm-qc' / 'qc' / 'slides.py'
    if not master.exists():
        pytest.skip('cbm-qc is not next to this repo')
    assert (here / 'src/cbmsvm/slides.py').read_text(encoding='utf-8') == master.read_text(encoding='utf-8')
