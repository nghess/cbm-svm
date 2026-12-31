"""One piece of the SVM rotation test (src/cbmsvm/rotate.py): one session, one region, one part. A Talapas array task runs one (bash-scripts/svm_rotate_batch.sh); it also runs here.

    python scripts/run_part.py cbm-odor 9005 x3 ob real --jobs 4          # the real spikes: every training set and test
    python scripts/run_part.py cbm-odor 9005 x3 ob shuffles0 --jobs 4     # shuffles 0-9 (shuffles1: 10-19, ... shuffles9)
    python scripts/run_part.py cbm-odor 9005 x3 ob subsets5 --jobs 4      # every draw of 5 units

Writes E:/<experiment>/output/svm_rotate/<mouse>/<session>/ (the folder and its _about.txt come from scripts/manifest.py, once per run):
    <region>_real.csv        one row per training set and test: n_bins, err, med, fold_mean, hit, and the same without spikes (err0, med0, hit0); rotate.py has the definitions
    <region>_real.npz        each pair's tested bins, folds and decoded regions ('<train>|<test>|bins', '|fold', '|decoded'), and every bin's position (x_px, y_px), region,
                             direction and trial, and the grid's edges: what the place-bin notebooks need
    <region>_shuffles<p>.csv as _real.csv, one row per shuffle and pair, with shuffle and shift_s
    <region>_shuffles<p>.npz each shuffle's decoded regions ('<shuffle>|<train>|<test>|decoded'), the tested bins and folds once
    <region>_subsets<n>.csv  as _real.csv, one row per draw and pair, with size, draw and unit_ids
Each file is written under a .partial name and renamed when done, so a task stopped half way leaves nothing that counts as done. A session with too few units, bins or run
bins writes a .csv with one row and the column skipped.
"""
import argparse
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from cbmcore.paths import Session
from cbmsvm import data, rotate, svm


def save_csv(T, path):
    tmp = path.with_name(path.name + '.partial')
    T.to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_npz(arrays, path):
    tmp = path.with_name(path.name + '.partial.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('experiment')
    p.add_argument('mouse')
    p.add_argument('session')
    p.add_argument('region', choices=('ob', 'hc'))
    p.add_argument('part', help='real, shuffles<p> (p 0-9) or subsets<size>')
    p.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    sess = Session(a.experiment, a.mouse, a.session)
    out = sess.output_dir(rotate.NAME)
    path = out / f'{a.region}_{a.part}.csv'
    if path.exists() and not a.overwrite:
        print(f'{path} exists: skipped (--overwrite to run again)')
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b = data.load(sess, a.region)
    lab = rotate.directions(sess, b)
    d = lab.direction.to_numpy()
    key = dict(experiment=a.experiment, mouse=a.mouse, session=a.session, region=a.region, units=b.counts.shape[1], bins=len(b),
               plus_bins=int((d == rotate.PLUS).sum()), minus_bins=int((d == rotate.MINUS).sum()))
    print(f'{a.experiment} {a.mouse}-{a.session} {a.region} {a.part}: {key["units"]} units, {len(b)} bins, {key["plus_bins"]} +y and {key["minus_bins"]} -y bins, {a.jobs} jobs', flush=True)
    short = (key['units'] < rotate.MIN_UNITS and not a.part.startswith('subsets')) or len(b) < svm.N_FOLDS * svm.N_BLOCKS * 10 or min(key['plus_bins'], key['minus_bins']) < 100
    if short:
        save_csv(pd.DataFrame([dict(key, skipped='too few units, bins or run bins')]), path)
        print('skipped: too few units, bins or run bins')
        return
    if a.part == 'real':
        T, bins = rotate.real(b, lab, jobs=a.jobs)
        save_npz(dict(bins, x_px=b.xy[:, 0], y_px=b.xy[:, 1], region=b.region, direction=d, trial=lab.trial.to_numpy(), x_edges=b.grid.x_edges, y_edges=b.grid.y_edges),
                 out / f'{a.region}_real.npz')
    elif a.part.startswith('shuffles'):
        T, bins = rotate.shuffles(b, lab, int(a.part[len('shuffles'):]), jobs=a.jobs)
        save_npz(bins, out / f'{a.region}_{a.part}.npz')
    elif a.part.startswith('subsets'):
        T = rotate.subsets(b, lab, int(a.part[len('subsets'):]), jobs=a.jobs)
    else:
        sys.exit(f'unknown part {a.part!r}')
    for k, v in reversed(key.items()):
        T.insert(0, k, v)
    save_csv(T.assign(seconds=round(time.time() - t0)), path)
    print(f'done in {time.time() - t0:.0f} s -> {path}', flush=True)


if __name__ == '__main__':
    main()
