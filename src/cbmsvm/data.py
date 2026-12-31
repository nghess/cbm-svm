"""One session as time bins of 200 ms: each unit's spike count, the nose's position and its region of the 12 x 5 grid. What the SVM decoder trains and tests on.

Sterrett et al.'s decoder (reference/sid-place-decoding, data_processing.py's preprocess_data, Oct 28, 2024; the methods draft in reference/) bins the data in 200 ms,
clips each session's positions to their 0.5th and 99.5th percentiles, and cuts that range into 12 x 5 regions of equal size. It has no speed filter. It keeps units
of more than 0.5 spikes/sec over the session (and its own checks of refractory violations and amplitudes, which cbm's curation stands in for here).
Here the same bins are put on the cbm sessions, under the rules of every cbm analysis (d:/code/CLAUDE.md):
    - cbmcore's search epoch only (the ITI included); a time bin is search only if every frame in it is;
    - every speed, as the authors (min_speed=None). min_speed=cbmcore.motion.MIN_SPEED (2 cm/s) keeps the bins whose every frame moves that fast (body centroid);
    - the nose inside cbmcore's place box on every frame, and no frame in a gap where SLEAP lost the nose for more than MAX_LOST frames in a row (events.csv has a
      straight line there, not where the mouse was; cbm-rotate-decoder and cbm-glm leave them out too). max_lost=None keeps them;
    - units: good + mua of one region from cbmcore.load_units, which leaves out the units flagged as a common signal, of more than MIN_RATE spikes/sec over the session.
Position is the nose, the mean over the bin's frames, clipped to the session's 0.5-99.5 percentile range (grid='session', the authors'); grid='box' uses cbmcore's place
box instead, unclipped. A time bin is BIN_FRAMES video frames in a row, cut from the start of each unbroken stretch of kept frames
(a frame left out, or more than MAX_GAP_MS between two frames, ends a stretch); the frames left over at a stretch's end are not used.

read_nose, sleap_nose and gap_length are copied from cbm-rotate-decoder's data.py (no imports across cbm projects).

    b = load(Session('cbm-odor', '9005', 'x3'))       # a Binned: counts (bins x units), xy (px), region, t_s
    b = load(sess, 'hc', min_speed=None)              # hc, every search frame
"""
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

from cbmcore import arena, epochs, events, label_epochs, load_events, load_units, paths
from cbmcore.motion import MIN_SPEED, velocity
from cbmcore.place import PlaceMaps

FPS = 30.0
BIN_FRAMES = 6                          # 200 ms, Sterrett et al.'s time bins
N_ALONG, N_ACROSS = 12, 5               # Sterrett et al.'s 12 x 5 regions: 12 along the box (y), 5 across it (x)
CLIP = 0.5                              # percent clipped at each end of each axis (the authors')
MIN_RATE = 0.5                          # spikes/sec over the session (the authors')
MAX_LOST = 5                            # frames in a row (0.17 s) without a nose that stay in; longer gaps are left out
MAX_GAP_MS = 100.0                      # more time between two frames ends a stretch
TYPES = {'cbm-odor': ('x',), 'cbm-vision': ('v',)}      # the task sessions


class Grid:
    """12 x 5 regions of the same size over a box ((x0, x1), (y0, y1)) px: a session's clipped range, or cbmcore's place box (arena.PLACE_BOX; 3.1 cm along the box and
    3.5 cm across it). Flat index ix * ny + iy, as cbmcore's arena.bin_index; the last region of each axis is closed on the right. centers: (n, 2) px."""

    def __init__(self, n_along=N_ALONG, n_across=N_ACROSS, box=arena.PLACE_BOX):
        (x0, x1), (y0, y1) = box
        self.x_edges, self.y_edges = np.linspace(x0, x1, n_across + 1), np.linspace(y0, y1, n_along + 1)
        self.nx, self.ny = n_across, n_along
        xc, yc = (self.x_edges[:-1] + self.x_edges[1:]) / 2, (self.y_edges[:-1] + self.y_edges[1:]) / 2
        self.centers = np.column_stack([np.repeat(xc, len(yc)), np.tile(yc, len(xc))])

    @property
    def n(self):
        return self.nx * self.ny

    def region(self, xy):
        """The region of each position (px); -1 outside the box or untracked."""
        xy = np.asarray(xy, float)
        return arena.bin_index(xy[:, 0], xy[:, 1], self.x_edges, self.y_edges)


GRID = Grid()


@dataclass
class Binned:
    """One session and region as time bins. counts: (bins x units) spikes; xy: (bins x 2) the nose's mean position, px; region: its region of `grid`; t_s: each bin's
    start, s from the session's first frame; frames: (bins x BIN_FRAMES) the video frames in each bin (rows of events.csv); units: one row per unit (cbmcore.load_units');
    frame_idx: events.csv's frame_idx of those frames (load sets it; None from build), to match other tables' frames."""
    label: str
    counts: np.ndarray
    xy: np.ndarray
    region: np.ndarray
    t_s: np.ndarray
    frames: np.ndarray
    units: pd.DataFrame
    grid: Grid = GRID
    frame_idx: np.ndarray = None

    def __len__(self):
        return len(self.region)


def sessions(experiment, region='ob'):
    """The experiment's task sessions (TYPES) with units of the region, less cbmcore.paths.BAD_SESSIONS."""
    return [s for s in paths.list_sessions(experiment, regions=(region,), drop_bad=True) if s.session_type in TYPES[experiment]]


def read_nose(file):
    """x, y (px; NaN where lost) and confidence of the nose for every video frame of a .predictions.slp file."""
    with h5py.File(file) as h:
        F, I, P = h['frames'][:], h['instances'][:], h['pred_points'][:]
    has = F['instance_id_end'] > F['instance_id_start']
    p = P[I['point_id_start'].astype(int)[F['instance_id_start'].astype(int)[has]]]             # the nose is an instance's first point
    out = np.full((int(F['frame_idx'].max()) + 1, 3), np.nan)
    out[F['frame_idx'].astype(int)[has]] = np.column_stack([p['x'], p['y'], p['score']])
    return out


def sleap_nose(sess, frame_idx, x, y):
    """The original nose at events.csv's rows (frame_idx; x, y: its nose, px): columns x, y, confidence. A folder can hold two .predictions.slp files (cbm-vision 9000-v5); the one whose positions
    events.csv has is used. Raises if there is none."""
    off = {}
    for file in sorted(sess.bonsai_dir.glob('*.predictions.slp')):
        nose = read_nose(file)
        nose = np.vstack([nose, np.full((max(0, frame_idx.max() + 1 - len(nose)), 3), np.nan)])[frame_idx]
        off[file.name] = np.nanmean(np.where(np.isnan(nose[:, 0]), np.nan, np.hypot(x - nose[:, 0], y - nose[:, 1]) > .01))
        if off[file.name] == 0:
            return nose
    raise ValueError(f'{sess.key}: events.csv holds the positions of no .predictions.slp file (share of frames that differ: {off})')


def gap_length(lost):
    """For every frame, the number of lost frames in a row that it belongs to (0: not lost)."""
    lost = np.asarray(lost, bool)
    part = np.cumsum(np.r_[True, np.diff(lost.astype(int)) != 0]) - 1
    return np.where(lost, np.bincount(part)[part], 0)


def kept(t_ms, x, y, bx, by, epoch, gap=None, min_speed=None, max_lost=MAX_LOST, box=arena.PLACE_BOX):
    """The frames a time bin may hold: search, the nose in the box, not in a long gap, moving (min_speed, cm/s, of the body centroid; None: any speed)."""
    (x0, x1), (y0, y1) = box
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (np.asarray(epoch) == epochs.SEARCH) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if max_lost is not None and gap is not None:
        ok &= np.asarray(gap) <= max_lost
    if min_speed is not None:
        vx, vy = velocity(np.asarray(t_ms, float), np.asarray(bx, float), np.asarray(by, float))
        ok &= np.nan_to_num(np.hypot(vx, vy)) >= min_speed
    return ok


def time_bins(t_ms, keep, bin_frames=BIN_FRAMES, max_gap_ms=MAX_GAP_MS):
    """(bins x bin_frames) frame indices: kept frames in a row, cut from the start of each stretch; a frame left out or a longer gap than max_gap_ms ends a stretch."""
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return np.zeros((0, bin_frames), int)
    t = np.asarray(t_ms, float)[idx]
    new = np.r_[True, (np.diff(idx) > 1) | (np.diff(t) > max_gap_ms)]
    first = np.flatnonzero(new)
    stretch = np.cumsum(new) - 1
    pos, size = np.arange(len(idx)) - first[stretch], np.bincount(stretch)
    whole = pos < (size[stretch] // bin_frames) * bin_frames
    return idx[whole].reshape(-1, bin_frames)


def session_grid(xy, clip=CLIP):
    """The authors' grid: 12 x 5 regions over each axis's clip-th to (100 - clip)-th percentile of the bins' positions."""
    (x0, x1), (y0, y1) = (np.percentile(xy[:, k], [clip, 100 - clip]) for k in (0, 1))
    return Grid(box=((x0, x1), (y0, y1)))


def build(label, t_ms, x, y, counts, units=None, bx=None, by=None, epoch=None, gap=None, min_speed=None, max_lost=MAX_LOST, bin_frames=BIN_FRAMES, grid='session'):
    """A Binned from per-frame arrays: t_ms (ephys clock), the nose x, y and the body centroid bx, by (px; the nose if None), epoch (cbmcore's labels; all search if None),
    gap (gap_length of the nose; no gaps if None), counts (frames x units). grid: 'session' (the authors': positions clipped, regions over their range), 'box' (cbmcore's
    place box, GRID) or a Grid. load uses it; so do the tests' synthetic sessions."""
    t_ms = np.asarray(t_ms, float)
    n = len(t_ms)
    bx, by = (x if bx is None else bx), (y if by is None else by)
    epoch = np.full(n, epochs.SEARCH) if epoch is None else epoch
    counts = np.asarray(counts)
    keep = kept(t_ms, x, y, bx, by, epoch, gap, min_speed, max_lost)
    f = time_bins(t_ms, keep, bin_frames)
    xy = np.column_stack([np.asarray(x, float)[f].mean(1), np.asarray(y, float)[f].mean(1)]) if len(f) else np.zeros((0, 2))
    if isinstance(grid, str):
        if grid not in ('session', 'box'):
            raise ValueError(f"grid must be 'session', 'box' or a Grid, not {grid!r}")
        grid = session_grid(xy) if grid == 'session' and len(xy) else GRID
    if len(xy):
        xy = np.clip(xy, [grid.x_edges[0], grid.y_edges[0]], [grid.x_edges[-1], grid.y_edges[-1]])        # a no-op on the place box: every frame is in it
    units = pd.DataFrame(dict(cluster_id=np.arange(counts.shape[1]))) if units is None else units.reset_index(drop=True)
    return Binned(label, counts[f].sum(1).astype(np.int32), xy, grid.region(xy), (t_ms[f[:, 0]] - t_ms[0]) / 1000.0 if len(f) else np.zeros(0), f, units, grid)


def load(sess, region='ob', min_speed=None, max_lost=MAX_LOST, bin_frames=BIN_FRAMES, grid='session', min_rate=MIN_RATE):
    """One session and region: frames from events.csv (ephys clock), cbmcore's epochs, the nose and the body centroid, the nose's gaps from SLEAP's own output (if
    max_lost is not None), and the spikes of every unit above min_rate spikes/sec over the session, each spike on its nearest frame (cbmcore.place.PlaceMaps)."""
    ev = load_events(sess)
    ev['epoch'] = label_epochs(ev)
    x, y = (ev[c].to_numpy(float) for c in events.xy('nose'))
    bx, by = (ev[c].to_numpy(float) for c in events.xy('centroid'))
    t_ms = ev['timestamp_ms'].to_numpy(float)
    gap = None if max_lost is None else gap_length(np.isnan(sleap_nose(sess, ev['frame_idx'].to_numpy(int), x, y)[:, 0]))
    pm = PlaceMaps(t_ms, x, y)
    u, spike_ms = load_units(sess, region)
    keep = np.flatnonzero(u['n_spikes'].to_numpy() / ((t_ms[-1] - t_ms[0]) / 1000.0) > min_rate)
    u, spike_ms = u.iloc[keep], [spike_ms[k] for k in keep]
    counts = np.zeros((len(t_ms), len(spike_ms)), np.int32)
    for k, s in enumerate(spike_ms):
        counts[:, k] = np.bincount(pm.spike_frames(s), minlength=len(t_ms))
    b = build(f'{sess.mouse}-{sess.session}', t_ms, x, y, counts, u, bx, by, ev['epoch'].to_numpy(), gap, min_speed, max_lost, bin_frames, grid)
    b.frame_idx = ev['frame_idx'].to_numpy(int)[b.frames]
    return b
