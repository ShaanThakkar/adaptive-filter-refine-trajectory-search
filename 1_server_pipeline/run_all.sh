#!/bin/bash
# =====================================================================================
# run_all.sh — ONE command that submits the whole project as parallel SLURM jobs.
# Run it on the LOGIN node (it only submits jobs, it does not compute anything):
#     bash /path/to/project/scripts/run_all.sh
#
#   prep  (1 job)        prepare data + patch ConvTraj + check exact distances
#     └─ train (5 jobs, 5 GPUs in parallel)   one ConvTraj model each
#          └─ eval  (5 jobs per model, in parallel, start as soon as THAT model is done)
#                 0 accuracy curves + refine timing | 1 brute | 2 Ball-tree | 3 HNSW | 4 full scan
#                   └─ summary (1 job, after everything)   results/summary_*.csv
#
# Options:   SKIP_PREP=1 bash run_all.sh      prep already done
#            ONLY="0 3" bash run_all.sh       only models 0 and 3 (numbers = RUNS below)
# Watch:     squeue -u $USER          Logs: /path/to/project/scripts/logs/trajsim/
# Cancel all: scancel -u $USER --name=ts_prep,ts_train,ts_eval,ts_summary
# =====================================================================================
set -e
CODE=/path/to/project/code
LOGS=/path/to/project/scripts/logs/trajsim
mkdir -p "$LOGS"

RUNS=("porto dtw 64" "porto dtw 256" "porto frechet 64" "geolife dtw 64" "geolife frechet 64")
ONLY=${ONLY:-"0 1 2 3 4"}

# ---- 1. prep
if [ "${SKIP_PREP:-0}" = "1" ]; then
    DEP_TRAIN=""
    echo "prep: skipped"
else
    PREP=$(sbatch --parsable "$CODE/prep.sbatch")
    DEP_TRAIN="--dependency=afterok:$PREP"
    echo "prep:  job $PREP"
fi

# ---- 2. training: one array task per model (array index = position in RUNS)
ARRAY=$(echo $ONLY | tr ' ' ',')
TRAIN=$(sbatch --parsable $DEP_TRAIN --array="$ARRAY" "$CODE/train.sbatch")
echo "train: job $TRAIN  (array tasks $ARRAY)"

# ---- 3. evaluation: for each model, 5 parallel pieces that wait only for THAT model
EVAL_IDS=""
for i in $ONLY; do
    read D M DIM <<< "${RUNS[$i]}"
    E=$(sbatch --parsable --dependency=afterok:${TRAIN}_${i} \
               --export=ALL,DATASET=$D,MEASURE=$M,DIM=$DIM \
               -J "ts_eval" "$CODE/eval_one.sbatch")
    EVAL_IDS="$EVAL_IDS:$E"
    echo "eval:  job $E  ($D $M $DIM, 5 parallel pieces)"
done

# ---- 4. one summary table after all evaluations (runs even if some failed)
S=$(sbatch --parsable --dependency=afterany$EVAL_IDS "$CODE/summary.sbatch")
echo "summary: job $S  -> $CODE/../results/summary_accuracy.csv, summary_timing.csv"
echo
squeue -u "$USER" -o "%.12i %.12j %.8T %.10M %.20R" | head -40
