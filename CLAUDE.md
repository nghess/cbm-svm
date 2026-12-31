# cbm-svm

@README.md

## Working here

- One aim: replicate Sterrett et al.'s SVM position decoder (the user, Dec 28, 2026) as the authors' code does it (`reference/sid-place-decoding/`, Oct 28, 2024;
  the methods draft in `reference/` describes it). The README's table maps each step of their code to this one; a departure is made only for a cbm rule or a bug,
  and said there. Don't tune the method toward better scores: it is a replication. The resubmission's decoders (`reference/rnp-place-decoding/`) are another method.
- **The rotation test** (`rotate.py`; the user, Dec 31, 2026) replicates cbm-rotate-decoder's notebooks with the authors' method: the only change is the split by run direction. Its runs are
  cbm-rotate-decoder's (read from its `rotate_decoder_runs/` table), its null shifts the spikes (100 shuffles), and both are the user's choices. It runs on Talapas
  (`bash-scripts/svm_rotate_batch.sh`); don't run the whole batch here.
- Run in the `sldata` env: `C:/ProgramData/anaconda3/envs/sldata/python.exe`. Code goes in `src/cbmsvm/`; run `pytest` after changing it.
- Take sessions, events, epochs, units, the arena and motion from `cbmcore`. Don't import from other cbm projects; code taken from one is copied and says where from.
- **Search epoch only** (every frame of a bin), every speed as the authors (`--moving` for ≥ 2 cm/s), the nose as position, no nose gaps of more than 5 frames, no common-signal units, no bad sessions
  (`d:/code/CLAUDE.md`). Settings that differ go to their own output folder (`scripts/run_sessions.py`'s `folder`).
- Outputs go to `E:/<experiment>/output/svm_rnp*/` through `cbmcore.outputs.output_dir`. Logs and slides go to the repo's `output/` (not in git). Papers and the authors'
  code go in `reference/` (not in git).
- Notebooks go at the repo root, numbered, and are named "cbm-svm nb<number>". Report results by mouse as well as over sessions: mice are the independent samples.
- **Figures speak for themselves and are slides** (`d:/code/CLAUDE.md`): draw with `slides.figure` and `slides.finish`, name every color and marker in a legend or color bar, and set
  no text size outside `slides.py`, which is a copy of cbm-qc's `qc/slides.py`: change it there. Colors and names come from cbm-qc (`4_style_guide.ipynb`).
- After spike sorting changes, a newly flagged common-signal unit or a new bad session, rerun `scripts/run_sessions.py --overwrite`.
