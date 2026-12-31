"""The pieces of the SVM rotation test, one line each ('<experiment> <mouse> <session> <region> <part>'), for bash-scripts/svm_rotate_batch.sh's job array.

The sessions are cbm-rotate-decoder's: the task sessions with at least rotate.MIN_UNITS units in both ob and hc (here the authors' units, > 0.5 spikes/sec over the session), less
cbmcore.paths.BAD_SESSIONS, that have cbm-rotate-decoder's runs (output/rotate_decoder_runs/). Parts: real, then shuffles0-9, then, for each mouse's two sessions with the most units
in the region that has fewer (cbm-rotate-decoder's results.richest), subsets of every size (rotate.sizes). Also makes output/svm_rotate/ with its _about.txt and writes its
sessions.csv (units per region, and whether the session is decoded).

    python scripts/manifest.py --experiment cbm-odor > manifest.txt          # also --parts real shuffles subsets, --per-mouse 2
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cbmcore import load_events, load_units
from cbmcore.outputs import output_dir
from cbmsvm import data, rotate

ABOUT = ("cbm-svm: Sterrett et al.'s SVM position decoder (one linear SVC per pair of the 12 x 5 regions, C 0.1, balanced, a majority vote; 200 ms bins; their 10 blocks x 10 folds; "
         "units of > 0.5 spikes/sec; search epoch, every speed, the nose, no long nose gaps, no common-signal units) trained on +y or -y runs (cbm-rotate-decoder's, read from "
         "output/rotate_decoder_runs/) and tested on the other, not rotated, rotated 180 deg or mirrored, as cbm-rotate-decoder's training sets and tests; null: the spikes shifted "
         "against the path, 100 shuffles; subsets of units (src/cbmsvm/rotate.py, scripts/run_part.py; Talapas: bash-scripts/svm_rotate_batch.sh). Per session: "
         "<region>_real.csv/.npz, <region>_shuffles<p>.csv/.npz, <region>_subsets<n>.csv; scripts/combine.py writes crossrun_, shuffles_ and subsets_<region>.csv")


def n_units(sess, region):
    """The units data.load keeps: more than data.MIN_RATE spikes/sec over the session."""
    t = load_events(sess, columns=['timestamp_ms'])['timestamp_ms'].to_numpy(float)
    u, _ = load_units(sess, region)
    return int((u['n_spikes'].to_numpy() / ((t[-1] - t[0]) / 1000.0) > data.MIN_RATE).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--experiment', required=True, choices=list(data.TYPES))
    p.add_argument('--parts', nargs='+', default=['real', 'shuffles', 'subsets'], choices=('real', 'shuffles', 'subsets'))
    p.add_argument('--per-mouse', type=int, default=2, help='sessions per mouse for the subsets')
    a = p.parse_args()
    e = a.experiment
    folder = output_dir(e, rotate.NAME, about=ABOUT)
    both = {s.key: s for s in data.sessions(e, 'ob')}
    rows = []
    for s in data.sessions(e, 'hc'):
        if s.key not in both:
            continue
        r = dict(mouse=s.mouse, session=s.session, runs=rotate.runs_file(s).exists())
        for region in ('ob', 'hc'):
            try:
                r[f'units_{region}'] = n_units(s, region)
            except Exception as ex:                                       # a session that cannot be read is listed, not decoded
                r[f'units_{region}'], r['problem'] = 0, repr(ex)
        r['decoded'] = r['runs'] and min(r['units_ob'], r['units_hc']) >= rotate.MIN_UNITS
        rows.append(r)
    S = pd.DataFrame(rows).sort_values(['mouse', 'session'])
    S.to_csv(folder / 'sessions.csv', index=False)
    D = S[S.decoded].copy()
    D['fewer'] = D[['units_ob', 'units_hc']].min(axis=1)
    rich = D.sort_values(['fewer', 'units_ob', 'units_hc'], ascending=False, kind='stable').groupby('mouse').head(a.per_mouse)
    lines = []
    if 'real' in a.parts:
        lines += [f'{e} {m} {s} {r} real' for m, s in zip(D.mouse, D.session) for r in ('ob', 'hc')]
    if 'shuffles' in a.parts:
        lines += [f'{e} {m} {s} {r} shuffles{k}' for k in range(rotate.N_PARTS) for m, s in zip(D.mouse, D.session) for r in ('ob', 'hc')]
    if 'subsets' in a.parts:
        lines += [f'{e} {m} {s} {r} subsets{n}' for _, x in rich.iterrows() for r in ('ob', 'hc') for n in rotate.sizes(x[f'units_{r}']) for m, s in [(x.mouse, x.session)]]
    print('\n'.join(lines))
    print(f'{e}: {len(S)} sessions with both regions, {len(D)} decoded ({D.mouse.nunique()} mice), {len(rich)} with subsets; {len(lines)} pieces', file=sys.stderr)


if __name__ == '__main__':
    main()
