"""Sterrett et al.'s SVM decoder on every task session of both experiments, ob and hc, with its null of shifted positions.

Writes E:/<experiment>/output/<name>/ (name: svm_rnp, with a suffix for each setting that differs from the defaults: _moving, _gaps_in, _box_grid):
    <mouse>/<session>/<region>_bins.csv      one row per time bin: t_s, fold (-1: never tested), x_cm, y_cm, region, decoded, err_cm (in a bin tested by two folds, the last)
    <mouse>/<session>/<region>_folds.csv     one row per fold: the real decoder's median error, and each shift's (null_<i>)
    <mouse>/<session>/<region>_summary.csv   one row: the session's scores (below)
    sessions_<region>.csv                    every session's summary row: experiment, mouse, session, region, units, bins, minutes, fold_mean (the mean of the 10 fold
                                             medians, the authors' score), median_err, mean_err (cm, over every tested bin), chance_median, chance_mean (the most visited
                                             region of the training bins, without spikes), null_fold_mean, null_median (the first shift), null_fold_mean_all (the mean over
                                             shifts), p (one-sided rank-sum test of the 10 fold medians against the first shift's), p_all (against every shift's)

    python scripts/run_sessions.py --jobs 12                       # both experiments and regions, one shift per session (the authors')
    python scripts/run_sessions.py --region ob --experiment cbm-odor --shifts 100
Options: --moving (2 cm/s on every frame of a bin), --keep-gaps, --box-grid (cbmcore's place box instead of each session's clipped range), --shifts, --min-units,
--overwrite, --combine-only.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from cbmcore.outputs import output_dir, output_root
from cbmcore.paths import Session
from cbmsvm import data, shuffle, svm

ABOUT = ("cbm-svm: Sterrett et al.'s SVM position decoder as in the authors' code (one linear SVC per pair of regions, C 0.1, balanced, a majority vote; rates in spikes/sec; "
         "12 x 5 regions; 200 ms time bins; 10 blocks x 10 folds; src/cbmsvm/svm.py) on {region} units of > 0.5 spikes/sec, search epoch only (every frame of a bin), the nose "
         "as position; null: positions reversed and shifted round in time against the spikes, one-sided rank-sum test (src/cbmsvm/shuffle.py). Settings: {settings}. "
         "One folder per setting")


def folder(a):
    return 'svm_rnp' + ('_moving' if a.moving else '') + ('_gaps_in' if a.keep_gaps else '') + ('_box_grid' if a.box_grid else '')


def settings(a):
    return (f"moving >= {data.MIN_SPEED:g} cm/s on every frame" if a.moving else 'every speed (the authors\')') + ', ' + \
           ('nose gaps kept' if a.keep_gaps else f'nose gaps of more than {data.MAX_LOST} frames left out') + ', ' + \
           ("regions over cbmcore's place box" if a.box_grid else "regions over each session's 0.5-99.5 percentile range (the authors')") + \
           f', {a.shifts} shift(s), units flagged as a common signal left out'


def one(experiment, mouse, session, region, a):
    sess = Session(experiment, mouse, session)
    out = sess.output_dir(folder(a))
    path = out / f'{region}_summary.csv'
    if path.exists() and not a.overwrite:
        return pd.read_csv(path, dtype={'mouse': str, 'session': str}).iloc[0].to_dict()
    b = data.load(sess, region, min_speed=data.MIN_SPEED if a.moving else None, max_lost=None if a.keep_gaps else data.MAX_LOST, grid='box' if a.box_grid else 'session')
    row = dict(experiment=experiment, mouse=mouse, session=session, region=region, units=b.counts.shape[1], bins=len(b), minutes=len(b) * data.BIN_FRAMES / data.FPS / 60)
    if b.counts.shape[1] < a.min_units or len(b) < 10 * svm.N_FOLDS * svm.N_BLOCKS:
        return dict(row, skipped='too few units or time bins')
    tests = svm.folds(len(b))
    preds = svm.cross_validate(b, tests)
    errs, base = svm.fold_errors(b, tests, preds), svm.chance(b, tests)
    s = svm.summary(errs)
    null = shuffle.run(b, tests, a.shifts, real=s['fold_medians'])
    n = len(b)
    pred, err, base = svm.per_bin(tests, preds, n), svm.per_bin(tests, errs, n, np.nan), np.concatenate(base)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(t_s=b.t_s, fold=svm.fold_labels(tests, n), x_cm=b.xy[:, 0] / data.arena.PX_PER_CM, y_cm=b.xy[:, 1] / data.arena.PX_PER_CM, region=b.region,
                      decoded=pred, err_cm=err)).to_csv(out / f'{region}_bins.csv', index=False)
    pd.DataFrame(dict(fold=np.arange(len(s['fold_medians'])), real=s['fold_medians'], **{f'null_{i}': m for i, m in enumerate(null['fold_medians'])})).to_csv(out / f'{region}_folds.csv', index=False)
    row.update(fold_mean=s['fold_mean'], median_err=s['median_err'], mean_err=s['mean_err'], chance_median=float(np.nanmedian(base)), chance_mean=float(np.nanmean(base)),
               null_fold_mean=float(null['fold_mean'][0]), null_median=float(null['median_err'][0]), null_fold_mean_all=float(null['fold_mean'].mean()),
               p=null['p'], p_all=null['p_all'], n_shifts=a.shifts)
    pd.DataFrame([row]).to_csv(path, index=False)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--experiment', choices=list(data.TYPES), nargs='+', default=list(data.TYPES))
    p.add_argument('--region', choices=('ob', 'hc'), nargs='+', default=['ob', 'hc'])
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--shifts', type=int, default=1, help="shifts of the positions per session (1: the draft's)")
    p.add_argument('--moving', action='store_true', help=f'only bins whose every frame moves at >= {data.MIN_SPEED:g} cm/s (the authors had no speed filter)')
    p.add_argument('--keep-gaps', action='store_true', help='keep the frames in long gaps of the nose')
    p.add_argument('--box-grid', action='store_true', help="regions over cbmcore's place box, not each session's clipped range")
    p.add_argument('--min-units', type=int, default=1)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--combine-only', action='store_true')
    a = p.parse_args()
    name = folder(a)
    for e in a.experiment:
        for r in a.region:
            output_dir(e, name, about=ABOUT.format(region=r, settings=settings(a)))
    todo = [(e, s.mouse, s.session, r) for e in a.experiment for r in a.region for s in data.sessions(e, r)]
    print(f'{len(todo)} sessions x regions -> output/{name}/', flush=True)
    rows, t0 = [], time.time()
    if a.combine_only:
        a.overwrite = False
        for k in todo:
            f = Session(*k[:3]).output_dir(name) / f'{k[3]}_summary.csv'
            if f.exists():
                rows.append(pd.read_csv(f, dtype={'mouse': str, 'session': str}).iloc[0].to_dict())
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            jobs = {pool.submit(one, *k, a): k for k in todo}
            for n, job in enumerate(as_completed(jobs), 1):
                k = jobs[job]
                try:
                    rows.append(job.result())
                    print(f'[{n}/{len(todo)}] {k[0]} {k[1]}-{k[2]} {k[3]} ({time.time() - t0:.0f} s)', flush=True)
                except Exception as ex:                                        # one failed session must not stop the rest
                    print(f'[{n}/{len(todo)}] {k[0]} {k[1]}-{k[2]} {k[3]} FAILED: {ex!r}', flush=True)
    T = pd.DataFrame(rows)
    for (e, r), g in T.groupby(['experiment', 'region']) if len(T) else ():
        g.sort_values(['mouse', 'session']).to_csv(output_root(e) / name / f'sessions_{r}.csv', index=False)
        print(e, r, f"{len(g)} sessions; median of the sessions' mean fold medians {g['fold_mean'].median():.2f} cm, null {g['null_fold_mean'].median():.2f} cm", flush=True)


if __name__ == '__main__':
    main()
