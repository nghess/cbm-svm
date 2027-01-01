#!/bin/bash
# =============================================================================
# svm_rotate_batch.sh
#
# Runs the SVM rotation test (src/cbmsvm/rotate.py, scripts/run_part.py) on
# Talapas: Sterrett et al.'s SVM decoder trained on +y or -y runs and tested on
# the other, with 100 shuffles of the spikes and subsets of units. One SLURM
# array task per piece: one session, one region, one part (real, shuffles0-9,
# subsets<n>). CPU only.
#
# Self-submitting, as cbm-dimreduction/bash-scripts/umap_batch.sh: run it once
# from a login node and it will (1) list the pieces (scripts/manifest.py: the
# sessions with >= 5 units in both ob and hc and cbm-rotate-decoder's runs),
# (2) drop the pieces already written, and (3) resubmit itself as job arrays
# over the rest, MAX_CONCURRENT at a time.
#
#   Usage (from the cbm-svm checkout, on a login node):
#     bash bash-scripts/svm_rotate_batch.sh --dry-run                    # print the plan, submit nothing
#     bash bash-scripts/svm_rotate_batch.sh --parts real --dry-run       # the real spikes only
#     bash bash-scripts/svm_rotate_batch.sh --parts real                 # submit them
#     bash bash-scripts/svm_rotate_batch.sh                              # everything not written yet
#     bash bash-scripts/svm_rotate_batch.sh --manifest FILE              # only FILE's pieces (e.g. combine.py's missing.txt)
#
#   Options:
#     -r, --data-root DIR   the folder that holds cbm-odor/ and cbm-vision/
#                           (default DATA_ROOT below); it becomes CBM_DATA_ROOT
#     -e, --experiment X    cbm-odor or cbm-vision; repeat for both (default both)
#         --parts P...      real, shuffles, subsets (default all three)
#         --manifest FILE   use FILE's lines instead of listing the pieces
#         --overwrite       run pieces that are already written
#         --dry-run         list the pieces, print the plan, exit
#     -h, --help            show this help
#
#   Monitor:   squeue -u $USER
#              sacct -j <JOB_ID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
#   Cancel:    scancel <JOB_ID>
#   After:     python scripts/combine.py   (on Talapas or here, once the
#              output/svm_rotate/ folders are copied back to E:)
#
# Results go to <data root>/<experiment>/output/svm_rotate/<mouse>/<session>/
# (run_part.py writes each file under a .partial name and renames it when done,
# so a stopped task leaves nothing that counts as done).
#
# No #SBATCH header on purpose: the array size is only known after the
# dispatcher lists the pieces, so every resource is passed to sbatch instead.
# =============================================================================

set -euo pipefail

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

DATA_ROOT="/scratch/smearlab"   # holds cbm-odor/ and cbm-vision/, laid out as on E:
EXPERIMENTS=()                  # empty: both; or set with -e
PARTS="real shuffles subsets"
OVERWRITE=0

# The cbm-classify env (as cbm-classify and cbm-dimreduction): numpy, scipy,
# scikit-learn, joblib, pandas, h5py and cbmcore. cbmsvm itself comes from
# this checkout (PYTHONPATH). The dispatcher checks the imports.
CONDA_ENV="/home/nhess/.conda/envs/cbm-classify"

# SLURM resources, per piece. From the desktop (9005-x3, Dec 31, 2026): one
# decoder trained on all 8,254 bins took 15 min (ob) and 19 min (hc) on one
# CPU for its 10 folds; a decoder of one direction trains on about a fifth of
# the bins. The folds run in parallel on CPUS cores (joblib; the same results
# as one core). Retune WALLTIME and MEM from the first real pieces' sacct.
# CPUS=10: the 10 folds in one round (8 ran them in two); more gain nothing.
# MAX_CONCURRENT is per job array, and the arrays run side by side.
ACCOUNT="smearlab"
PARTITION="compute"             # verify against: sinfo -o "%P"
CPUS=10
MEM="16G"
WALLTIME="0-04:00:00"           # per piece, not total
MAX_CONCURRENT=100
ARRAY_CHUNK=1000                # pieces per job array (stay under MaxArraySize: scontrol show config | grep MaxArraySize)

# =============================================================================
# shared
# =============================================================================

activate_env() {
  set +u                                # conda's hook and activate trip `set -u`
  module load miniconda3
  eval "$(conda shell.bash hook)"
  conda activate "$CONDA_ENV"
  set -u
  # The env's own libstdc++ first (see cbm-dimreduction/bash-scripts/umap_batch.sh).
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

done_file() {   # <experiment> <mouse> <session> <region> <part>
  echo "$DATA_ROOT/$1/output/svm_rotate/$2/$3/${4}_${5}.csv"
}

# =============================================================================
# DISPATCHER -- runs on the login node when SLURM_ARRAY_TASK_ID is unset
# =============================================================================

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

  DRY_RUN=0
  GIVEN=""
  while (( $# )); do
    case "$1" in
      -r|--data-root) DATA_ROOT="${2:?$1 requires a directory}"; shift 2 ;;
      -e|--experiment) EXPERIMENTS+=("${2:?$1 requires cbm-odor or cbm-vision}"); shift 2 ;;
      --parts)        shift; PARTS=""; while (( $# )) && [[ "$1" != -* ]]; do PARTS="$PARTS $1"; shift; done ;;
      --manifest)     GIVEN="$(readlink -f "${2:?$1 requires a file}")"; shift 2 ;;
      --overwrite)    OVERWRITE=1; shift ;;
      --dry-run)      DRY_RUN=1; shift ;;
      -h|--help)      sed -n '2,/^# =====*$/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; exit 0 ;;
      *)              echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 1 ;;
    esac
  done
  (( ${#EXPERIMENTS[@]} )) || EXPERIMENTS=(cbm-odor cbm-vision)
  DATA_ROOT="$(readlink -f "$DATA_ROOT")"

  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
  CODE_DIR="$(dirname "$SCRIPT_DIR")"   # the cbm-svm checkout

  # Preflight: fail here rather than after waiting in the queue.
  [[ -f "$CODE_DIR/src/cbmsvm/rotate.py" ]] || { echo "ERROR: src/cbmsvm/rotate.py not found in $CODE_DIR" >&2; exit 1; }
  [[ -d "$CONDA_ENV" ]] || { echo "ERROR: conda env not found: $CONDA_ENV" >&2; exit 1; }
  for e in "${EXPERIMENTS[@]}"; do
    [[ -d "$DATA_ROOT/$e" ]] || { echo "ERROR: $DATA_ROOT/$e not found" >&2; exit 1; }
    [[ -d "$DATA_ROOT/$e/output/rotate_decoder_runs" ]] || {
      echo "ERROR: $DATA_ROOT/$e/output/rotate_decoder_runs/ not found: copy cbm-rotate-decoder's runs from E: first" >&2; exit 1; }
  done
  activate_env
  export CBM_DATA_ROOT="$DATA_ROOT"
  export PYTHONPATH="$CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
  python - <<'PY' || { echo "ERROR: env '$CONDA_ENV' cannot run cbmsvm (see above)" >&2; exit 1; }
import cbmcore, sklearn, joblib, h5py, pandas
from cbmcore import motion, paths
from cbmsvm import rotate
print(f'cbmcore {cbmcore.__file__} (MIN_SPEED {motion.MIN_SPEED}, {len(paths.BAD_SESSIONS)} bad sessions), scikit-learn {sklearn.__version__}, data root {paths.DATA_ROOT}')
PY

  mkdir -p "$SCRIPT_DIR/logs" "$SCRIPT_DIR/manifests"
  STAMP="$(date +%Y%m%d_%H%M%S)"
  ALL="$SCRIPT_DIR/manifests/svm_rotate_all_${STAMP}.txt"
  if [[ -n "$GIVEN" ]]; then
    cp "$GIVEN" "$ALL"
  else
    : > "$ALL"
    for e in "${EXPERIMENTS[@]}"; do
      echo "Listing the pieces of $e (reads every session's units; a few minutes) ..."
      # shellcheck disable=SC2086
      python "$CODE_DIR/scripts/manifest.py" --experiment "$e" --parts $PARTS >> "$ALL"
    done
  fi

  MANIFEST="$SCRIPT_DIR/manifests/svm_rotate_todo_${STAMP}.txt"
  : > "$MANIFEST"
  while read -r e m s r part; do
    [[ -n "$e" ]] || continue
    [[ -s "$(done_file "$e" "$m" "$s" "$r" "$part")" && "$OVERWRITE" != "1" ]] || echo "$e $m $s $r $part" >> "$MANIFEST"
  done < "$ALL"
  N_ALL=$(grep -c . "$ALL" || true)
  N=$(grep -c . "$MANIFEST" || true)

  echo "Pieces   : $N_ALL listed, $N to run (OVERWRITE=$OVERWRITE)"
  echo "By part  :"; awk '{sub(/[0-9]+$/, "", $5); print "  " $1, $4, $5}' "$MANIFEST" | sort | uniq -c
  echo "Manifest : $MANIFEST"
  echo "Data     : $DATA_ROOT (${EXPERIMENTS[*]})"
  echo "Code     : $CODE_DIR ($(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout'))"
  echo "Env      : $CONDA_ENV"
  echo "Resources: $PARTITION, $CPUS cpus, $MEM, $WALLTIME per piece, $MAX_CONCURRENT at a time"

  (( N > 0 )) || { echo; echo "Nothing to do: every piece is written."; exit 0; }
  if (( DRY_RUN )); then
    echo; echo "First pieces:"; head -n 10 "$MANIFEST" | sed 's/^/  /'
    echo; echo "Dry run -- nothing submitted."
    exit 0
  fi

  cd "$SCRIPT_DIR"
  for v in $(compgen -v | grep '^SLURM_' || true); do unset "$v"; done   # see umap_batch.sh
  for (( OFFSET = 0; OFFSET < N; OFFSET += ARRAY_CHUNK )); do
    LAST=$(( (N - OFFSET < ARRAY_CHUNK ? N - OFFSET : ARRAY_CHUNK) - 1 ))
    sbatch --array=0-${LAST}%${MAX_CONCURRENT} \
           --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --ntasks=1 \
           --cpus-per-task="$CPUS" --mem="$MEM" --time="$WALLTIME" \
           --job-name="svm_rotate" \
           --output="logs/svm_rotate_%A_%a.out" --error="logs/svm_rotate_%A_%a.err" \
           --requeue \
           --export=ALL,SVM_MANIFEST="$MANIFEST",SVM_OFFSET="$OFFSET",SVM_DATA_ROOT="$DATA_ROOT",SVM_CODE_DIR="$CODE_DIR",SVM_OVERWRITE="$OVERWRITE" \
           "$SCRIPT_PATH"
  done
  exit 0
fi

# =============================================================================
# WORKER -- one piece per array task
# =============================================================================

MANIFEST="${SVM_MANIFEST:?SVM_MANIFEST unset; run this script directly, do not sbatch it}"
DATA_ROOT="${SVM_DATA_ROOT:?SVM_DATA_ROOT unset}"
CODE_DIR="${SVM_CODE_DIR:?SVM_CODE_DIR unset}"
OVERWRITE="${SVM_OVERWRITE:-0}"
INDEX=$(( ${SVM_OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
read -r E M S R PART <<< "$(sed -n "$((INDEX + 1))p" "$MANIFEST")"
[[ -n "${PART:-}" ]] || { echo "ERROR: no manifest line for index $INDEX" >&2; exit 1; }
OUT="$(done_file "$E" "$M" "$S" "$R" "$PART")"

echo "Task    : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} (piece $INDEX) on $(hostname), ${SLURM_CPUS_PER_TASK:-1} cpus"
echo "Piece   : $E $M-$S $R $PART"
echo "Output  : $OUT"
echo "Started : $(date -Is)"

if [[ -s "$OUT" && "$OVERWRITE" != "1" ]]; then
  echo "Already written -- skipping. Use --overwrite to force."
  exit 0
fi
[[ -d "$DATA_ROOT/$E" ]] || { echo "ERROR: data not readable from $(hostname): $DATA_ROOT/$E" >&2; exit 1; }

activate_env
export CBM_DATA_ROOT="$DATA_ROOT"
export PYTHONPATH="$CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # parallel over folds (joblib), one thread each

OVERWRITE_ARG=()
[[ "$OVERWRITE" == "1" ]] && OVERWRITE_ARG=( --overwrite )
python "$CODE_DIR/scripts/run_part.py" "$E" "$M" "$S" "$R" "$PART" --jobs "${SLURM_CPUS_PER_TASK:-1}" "${OVERWRITE_ARG[@]}"

[[ -s "$OUT" ]] || { echo "ERROR: $OUT not written" >&2; exit 1; }
echo "Finished: $(date -Is)"
