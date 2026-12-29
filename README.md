# cbm-svm

A replication of **Sterrett et al.'s SVM position decoder** on the cbm sessions (the user, Dec 28, 2026). It decodes the nose's place from ob or hc firing rates in 200 ms time bins, with
one linear SVM for every pair of the box's 60 regions and a majority vote. The aim is to see what their method gives on these data, beside cbm-rotate-decoder's decoders, which also use
200 ms time bins since Dec 28, 2026.

**Status: set up, not run yet** (Dec 28, 2026). The code, tests and batch script are ready; there are no tables or notebooks yet.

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
| `slides.py` | The slide format, an exact copy of cbm-qc's `qc/slides.py` (the master; `pytest` checks that they match) |

## Batch script

    python scripts/run_sessions.py --jobs 12        # both tasks, ob and hc, one shift per session (the authors'); not run or timed yet
    python scripts/run_sessions.py --region ob --experiment cbm-odor --shifts 100 --jobs 12
Options: `--moving`, `--keep-gaps`, `--box-grid` (cbmcore's place box instead of each session's clipped range), `--shifts`, `--min-units`, `--overwrite`, `--combine-only`.

It writes `E:/<experiment>/output/svm_rnp/`. Each setting that differs from the defaults adds to the folder's name (`_moving`, `_gaps_in`, `_box_grid`), so a run with other
settings never overwrites another. The folder holds `sessions_<region>.csv` (one row per session: units, time bins, the mean of the 10 fold medians, median and mean error, the same without
spikes and with shifted positions, p) and, in `<mouse>/<session>/`, `<region>_bins.csv` (every time bin: fold, position, decoded region, error), `<region>_folds.csv` (each fold's median
error, real and shifted) and `<region>_summary.csv`. A session needs at least 1,000 bins (200 s) and one unit.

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
