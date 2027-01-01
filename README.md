# cbm-svm

A replication of **Sterrett et al.'s SVM position decoder** on the cbm sessions (the user, Dec 28, 2026). It decodes the nose's place from ob or hc firing rates in 200 ms time bins, with
one linear SVM for every pair of the box's 60 regions and a majority vote. The aim is to see what their method gives on these data, beside cbm-rotate-decoder's decoders, which also use
200 ms time bins since Dec 28, 2026.

**Status (Dec 31, 2026): set up for Talapas, not run yet.** Two analyses use the same decoder:
- **The rotation test** (the user, Dec 31, 2026; `rotate.py`, below): the decoder trained on runs in one direction along the box and tested on the other, to replicate cbm-rotate-decoder's
  notebooks with Sterrett et al.'s method. It runs on Talapas (`bash-scripts/svm_rotate_batch.sh`). Only one piece has run so far, a check on this machine.
- **The replication on whole sessions** (`scripts/run_sessions.py`): not run yet.

## Sources (in `reference/`, not in git)

- **`sid-place-decoding/`: the authors' code**, Sid Rafilson's github.com/Sid-Rafilson-1617/Place-Decoding ("Analysis code used for estimating the position of a mouse from spike data (Sterrett
  et al., 2025)"; public; last commit `07bff4f`, Oct 28, 2024). `data_processing.py` (`preprocess_data`, `cv_split`, `process_fold`, `decoding_err_multithreadCV`), `place_decoding.ipynb`
  and `hypothesis_testing.py`. **This repo follows it.**
- `sterrett_etal_2025_place_decoding_methods_draft.docx`: the methods the user wrote for the paper (Oct 30, 2024), which describe that code.
- `rnp-place-decoding/`: Smear-Lab/rnp-place-decoding, the resubmission's decoders (2026; last commit `d4fdc94`, Dec 24, 2026). Its version of record (`svm/svm_place_decoder.py`) departs from the
  paper on purpose: one-vs-rest `LinearSVC`, an 8 × 3 grid, 5 interleaved folds, the spikes shifted, a 1,000-shift null per session, and a cross-session null as the main test. Not replicated here.

## The method, as in the authors' code

| The authors' code | Here |
|---|---|
| `bin_size=20` steps of 10 ms: 200 ms bins; the position is the mean over the bin | 6 video frames in a row (`data.BIN_FRAMES`); the nose's mean over the bin's frames |
| positions clipped to each axis's 0.5th-99.5th percentile, rescaled to 1200 × 500 | clipped the same way; the regions span the clipped range (`grid='session'`) |
| `nx, ny = 12, 5`: 60 regions of the same size | 12 along the box × 5 across it (`data.Grid`) |
| units of > 0.5 spikes/sec over the session, < 5% refractory violations at 1.5 ms, < 10% negative amplitudes | > 0.5 spikes/sec over the session; cbm's curation (good and mua) stands in for the other two |
| features: each unit's rate in the bin, in spikes/sec | the same (`svm.rates`) |
| one `SVC(kernel='linear', class_weight='balanced', C=0.1)` per pair of regions, trained on those two regions' bins only | the same (`svm.SVMDecoder`); its fast tally is tested against the authors' loop |
| a vote from every pair; `np.argmax` of the votes (ties to the lower region); the region's center | the same |
| `cv_split(k_CV=10, n_blocks=10)`: 10 blocks of n // 10 bins, fold k the k-th tenth of every block | the same arithmetic (`svm.folds`), tested against a copy of `cv_split`. Float rounding can put a bin in two folds or none; bins after the last block are never tested |
| the session's score: the 10 fold medians (cm) | `fold_medians` and their mean, `fold_mean` |
| null: `np.roll(data_pos[::-1], k)`, k from `randint(n // 10, n - n // 10)`, **one shift per session**, decoded the same way | reversed and shifted the same way, **along time only** (below); `--shifts` for more |
| `ranksums(real fold medians, shuffled fold medians, alternative='less')` | the same (`p`) |

**A bug in the authors' null, not copied.** `np.roll` without an axis rolls the (bins × 2) position array flattened. An even k shifts the positions by k / 2 bins; an odd k also swaps x and y,
so about half the sessions' shuffles were scored against swapped positions, many outside the box, which makes the shuffled error larger than a true null's. Here the positions move along time
(`axis=0`). The resubmission's code shifts the spikes along time correctly (`np.roll(X, shift, axis=1)`).

**Not replicated:** the floor rotation and its 180° rotation of the decoded path (`decoding_err_floorflip`); the cbm tasks have no rotated floor. cbm-rotate-decoder asks the cbm form of that
question.

## The rotation test (`rotate.py`; the user, Dec 31, 2026)

**Aim:** cbm-rotate-decoder's notebooks (nb1, nb2, nb3, nb7, nb8 and the summary, nb9) with Sterrett et al.'s decoder. **Everything is the authors' but the split by run direction** (the user):
their regions, 200 ms bins, units, SVMs and 10 blocks × 10 folds. What is cbm-rotate-decoder's:

| | Here |
|---|---|
| Runs (the user's choice, Dec 31, 2026) | **cbm-rotate-decoder's own**, read from its `output/rotate_decoder_runs/<mouse>/<session>/frames.npz` (`run_out`, `direction`): a bin is a +y or −y bin when every frame is in one run. The other bins count for the folds, but no decoder trains or is tested on them |
| Sessions | cbm-rotate-decoder's: at least 5 units in both ob and hc (here the authors' units) and its runs: the same 51 odor and 38 vision sessions |
| Training sets and tests | its six training sets (+y, −y, pooled with the same amount of data from trial halves, as they are or rotated, and pooled with every run bin, as they are or rotated) and its tests (+y, −y; not rotated, rotated 180° or, as the control, mirrored in y) |
| Rotation | about the center of the session's grid, so each region becomes a region (`view_region`) |
| Score | the error from the decoded region's center to the nose (cm) over every tested bin: mean (`err`), median (`med`), the mean of the 10 fold medians (`fold_mean`, the authors' score); `hit`, the share decoded to the right region. There are no bits: an SVM gives no probabilities |
| Without spikes | the region the tested direction's training bins visit most (`err0`): the counterpart of cbm-rotate-decoder's decoder without spikes, whose prior comes from the tested runs |
| Null (the user's choice, Dec 31, 2026) | **the spikes shifted, not the authors' reversed positions**: all units' counts move together by at least 1 min round the end, among the run bins, and the +y and −y decoders are trained again; 100 shuffles per session (cbm-rotate-decoder's rule and number). An SVM learns where its training runs go as well as the spikes, so a rotated test can win without them; this null keeps the runs and so measures that. The authors' null reverses the positions in time, which turns +y runs into −y runs |
| Subsets of units | cbm-rotate-decoder's sizes, draws and pairs, each mouse's two sessions with the most units |

**Cost.** On this machine one decoder trained on all of 9005-x3's 8,254 bins took 15 min (ob) and 19 min (hc) for its 10 folds on one core. A decoder of one direction trains on about a fifth of
the bins. The check piece (Dec 31, 2026, 9005-x3 ob, 17 units, 1,423 +y and 1,529 −y bins) took 178 s on 8 cores for all six training sets and 32 tests. A piece of 10 shuffles trains about three times as much.
The whole test is 2,216 pieces: per session and region one `real` piece (every training set) and ten `shuffles<p>` pieces of 10 shuffles, and the `subsets<n>` pieces.

## Running it on Talapas

`bash-scripts/svm_rotate_batch.sh` follows cbm-dimreduction's `umap_batch.sh`: run it from a login node in a checkout of this repo; it lists the pieces (`scripts/manifest.py`), leaves out
those already written, and submits itself as job arrays, one piece per task (10 cores, one per fold, since Dec 31, 2026; more gain nothing; `CONFIGURATION` at its top has the resources). `MAX_CONCURRENT` (100) holds for each job array of up to 1,000 pieces, and the arrays run side by side: at most 300 tasks for the whole test.

    git clone https://github.com/nghess/cbm-svm.git && cd cbm-svm          # or git pull; cbm-core in the env must be current too
    bash bash-scripts/svm_rotate_batch.sh --dry-run                         # the plan: pieces by part, resources, the env check
    bash bash-scripts/svm_rotate_batch.sh --parts real                      # the real spikes first (178 pieces)
    bash bash-scripts/svm_rotate_batch.sh                                   # then everything else not written yet
    python scripts/combine.py                                               # the tables; also lists the missing pieces in missing.txt
    bash bash-scripts/svm_rotate_batch.sh --manifest /scratch/smearlab/cbm-odor/output/svm_rotate/missing.txt     # run only those

It needs, under `/scratch/smearlab/<experiment>/` (`--data-root`): the data as on E: (events, `<region>-ks/`, `<region>-stats/common_signal.csv`, SLEAP's `.predictions.slp` in
`bonsai/`) and **cbm-rotate-decoder's `output/rotate_decoder_runs/`**, which is new (Dec 28, 2026) and must be copied from E: (only its `frames.npz` files are read: 89 files, 157 MB for both experiments); the dry run stops
if it is not there. It uses the `cbm-classify` conda env (`CONDA_ENV`), with this checkout's `src/` on `PYTHONPATH`. Copy `output/svm_rotate/` back to E: for the notebooks.

## The cbm rules applied (d:/code/CLAUDE.md)

- **Search epoch only**, from cbmcore's labels: a time bin is used only if every frame in it is search. (The authors kept all free-moving time.)
- **Every speed**, as the authors. `--moving` keeps only bins whose every frame moves at ≥ 2 cm/s (body centroid, `cbmcore.motion`), in its own folder.
- **The nose is the position**, inside cbmcore's place box on every frame of a bin.
- **No nose gaps of more than 5 frames** (as cbm-rotate-decoder and cbm-glm): `--keep-gaps` keeps them.
- **No units flagged as a common signal** (`cbmcore.load_units` drops them) and **no bad sessions** (`cbmcore.paths.BAD_SESSIONS`). Task sessions only (`x` in cbm-odor, `v` in cbm-vision).

**What to know before reading the results.** Each fold tests 10 stretches of n / 100 bins (43 bins, 9 s, in 9005-x3's ob), so every tested bin has training bins next to it in time. That is the authors' design. It makes
the decoder look better than it would with whole trials held out (cbm-rotate-decoder, cbm-decode). The shuffle keeps the positions' own time course, so it does not undo that.

## Code (`src/cbmsvm/`)

| File | Contents |
|---|---|
| `data.py` | `load` (one session and region as a `Binned`: spike counts, the nose's mean position and region, start time and frames of every 200 ms bin), `build` (the same from arrays, for the tests), `kept` (the frames a bin may hold), `time_bins`, `Grid`, `session_grid` (the authors' clipped range) and `GRID` (cbmcore's place box), `sessions`, `BIN_FRAMES`, `MIN_RATE`; `read_nose`, `sleap_nose`, `gap_length` and `MAX_LOST`, copied from cbm-rotate-decoder |
| `svm.py` | `SVMDecoder` (`fit`, `votes`, `predict`), `folds` (the authors' 10 test sets), `fold_labels`, `per_bin`, `rates`, `cross_validate`, `fold_errors` (cm), `chance` (the most visited region, without spikes: not the authors', for scale), `summary` |
| `shuffle.py` | The null: `shifts`, `moved` (positions reversed and shifted round in time), `run` (one session: each shift's fold medians and the rank-sum test) |
| `rotate.py` | The rotation test: `directions` (each bin's run direction, from cbm-rotate-decoder's runs), `view_xy` and `view_region` (rotated, mirrored), `training_sets`, `real`, `shuffles` (the spikes shifted), `subsets`, and the constants (`TRAIN`, `TESTS`, `PAIRS`, `N_SHUFFLES`, `PER_PART`) |
| `slides.py` | The slide format, an exact copy of cbm-qc's `qc/slides.py` (the master; `pytest` checks that they match) |

## Batch script

    python scripts/run_sessions.py --jobs 12        # both tasks, ob and hc, one shift per session (the authors'); not run or timed yet
    python scripts/run_sessions.py --region ob --experiment cbm-odor --shifts 100 --jobs 12
Options: `--moving`, `--keep-gaps`, `--box-grid` (cbmcore's place box instead of each session's clipped range), `--shifts`, `--min-units`, `--overwrite`, `--combine-only`.

It writes `E:/<experiment>/output/svm_rnp/`. Each setting that differs from the defaults adds to the folder's name (`_moving`, `_gaps_in`, `_box_grid`), so a run with other
settings never overwrites another. The folder holds `sessions_<region>.csv` (one row per session: units, time bins, the mean of the 10 fold medians, median and mean error, the same without
spikes and with shifted positions, p) and, in `<mouse>/<session>/`, `<region>_bins.csv` (every time bin: fold, position, decoded region, error), `<region>_folds.csv` (each fold's median
error, real and shifted) and `<region>_summary.csv`. A session needs at least 1,000 bins (200 s) and one unit.

For the rotation test (above): `scripts/manifest.py` (the pieces, and `output/svm_rotate/sessions.csv`), `scripts/run_part.py` (one piece; Talapas runs it), `scripts/combine.py` (the tables:
`crossrun_<region>.csv`, `shuffles_<region>.csv`, `subsets_<region>.csv` in `output/svm_rotate/`). Per session, `<region>_real.npz` and `<region>_shuffles<p>.npz` keep every tested
bin's decoded region, for the place-bin notebooks.

## Setup

Runs in the `sldata` env (`C:/ProgramData/anaconda3/envs/sldata/python.exe`). The code is a package in `src/cbmsvm`, installed editable:

    C:/ProgramData/anaconda3/envs/sldata/python.exe -m pip install --user --no-deps --no-build-isolation -e d:/code/cbm-svm
    C:/ProgramData/anaconda3/envs/sldata/python.exe -m pytest      # from d:/code/cbm-svm; simulated sessions, no data needed (~2.5 min)

Data are read through cbmcore from `E:/<experiment>/`: events, cbmcore's epochs, ob and hc units, and the nose's lost frames from SLEAP's `.predictions.slp` files. Style (colors, names,
figure format) comes from cbm-qc (`d:/code/cbm-qc/4_style_guide.ipynb`, `qc/slides.py`); the cross-project rules are in `d:/code/CLAUDE.md`.

## References

- Sterrett et al. (2025). Olfactory bulb tracks breathing rhythms and place in freely behaving mice. eLife (reviewed preprint). Code: Sid-Rafilson-1617/Place-Decoding; methods draft in `reference/`.
- Stefanini F, Kushnir L, Jimenez JC, Jennings JH, Woods NI, Stuber GD, Kheirbek MA, Hen R, Fusi S (2020). A distributed neural code in the dentate gyrus and in CA1. Neuron 107:703-716. (Not in `reference/` yet.)
- Cortes C, Vapnik V (1995). Support-vector networks. Machine Learning 20:273-297.

## Related

- **cbm-decode** has a round-robin SVM of its own (`svm.py`: an RBF kernel, square-root and z-scored counts, cbmcore's 7 × 15 bins, whole trials held out). This repo copies none of its code.
- **cbm-rotate-decoder** uses the same 200 ms time bins since Dec 28, 2026. Its README warns that decoders that learn where the training runs go together with the spikes (SVM, k-NN) decode ob's −y runs better rotated even with shuffled spikes, so an SVM rotation test would need that control.
- The user plans to merge the cbm decoders into cbm-decode eventually (Dec 22, 2026).
