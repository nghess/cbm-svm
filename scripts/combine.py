"""Put the pieces of the SVM rotation test together (after bash-scripts/svm_rotate_batch.sh, or scripts/run_part.py here), and say which are missing.

    python scripts/combine.py --experiment cbm-odor cbm-vision

Reads E:/<experiment>/output/svm_rotate/sessions.csv (scripts/manifest.py) and every session's pieces; writes in that folder, for each region:
    crossrun_<region>.csv    every <region>_real.csv: one row per session, training set and test
    shuffles_<region>.csv    every <region>_shuffles<p>.csv: one row per session, shuffle, training set and test
    subsets_<region>.csv     every <region>_subsets<n>.csv: one row per session, size, draw, training set and test
    missing.txt              the pieces not written yet, as manifest lines: give it to svm_rotate_batch.sh --manifest to run only those
"""
import argparse

import pandas as pd

from cbmcore.outputs import output_root
from cbmcore.paths import Session
from cbmsvm import data, rotate

STR = {'mouse': str, 'session': str}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--experiment', nargs='+', default=list(data.TYPES), choices=list(data.TYPES))
    a = p.parse_args()
    for e in a.experiment:
        folder = output_root(e) / rotate.NAME
        S = pd.read_csv(folder / 'sessions.csv', dtype=STR)
        S = S[S.decoded]
        missing, n = [], 0
        for region in ('ob', 'hc'):
            tables = {'crossrun': [], 'shuffles': [], 'subsets': []}
            for m, s in zip(S.mouse, S.session):
                out = Session(e, m, s).output_dir(rotate.NAME)
                for part in ['real'] + [f'shuffles{k}' for k in range(rotate.N_PARTS)]:
                    f = out / f'{region}_{part}.csv'
                    n += 1
                    if f.exists():
                        tables['crossrun' if part == 'real' else 'shuffles'].append(pd.read_csv(f, dtype=STR))
                    else:
                        missing.append(f'{e} {m} {s} {region} {part}')
                tables['subsets'] += [pd.read_csv(f, dtype=STR) for f in sorted(out.glob(f'{region}_subsets*.csv'))]
            for name, T in tables.items():
                if T:
                    T = pd.concat(T, ignore_index=True)
                    T.to_csv(folder / f'{name}_{region}.csv', index=False)
                    skipped = T['skipped'].notna().sum() if 'skipped' in T else 0
                    print(f'{e} {region} {name}: {len(T)} rows from {T.groupby(["mouse", "session"]).ngroups} sessions' + (f', {skipped} skipped' if skipped else ''))
        (folder / 'missing.txt').write_text('\n'.join(missing) + ('\n' if missing else ''))
        print(f'{e}: {n - len(missing)} of {n} real and shuffle pieces done; the missing ones are in {folder / "missing.txt"} (subsets are not counted)')


if __name__ == '__main__':
    main()
