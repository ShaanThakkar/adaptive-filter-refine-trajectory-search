#!/bin/bash
# =====================================================================================
# run_final.sh — submit the FINAL experiments (models are already trained).
# Run on the LOGIN node:   bash /path/to/project/scripts/run_final.sh
#
#   final (5 jobs in parallel, one per model)
#      every filter  : brute force (exact kNN) | Ball-tree (exact kNN) | HNSW (ANN)
#      every rule    : ConvTraj alone, fixed c*k, v1 gap, v2/v3 radius, v4 bound,
#                      v5 learned budget, v6 learned stopping, v6-lite, oracle
#        └─ figures (1 job, after all 5 finish)  -> /path/to/project/final_bundle.tar.gz
#
# Options:  ONLY="0 3" bash run_final.sh   only some models (0..4 = list in final.sbatch)
#           FIG_ONLY=1 bash run_final.sh   only redo the figures/report
# Watch:    squeue -u $USER      Logs: /path/to/project/scripts/logs/trajsim/final_*
# =====================================================================================
set -e
CODE=/path/to/project/code
mkdir -p /path/to/project/scripts/logs/trajsim
if [ "${FIG_ONLY:-0}" = "1" ]; then
    echo "figures: job $(sbatch --parsable "$CODE/figures.sbatch")"; exit 0
fi
ARRAY=$(echo ${ONLY:-"0 1 2 3 4"} | tr ' ' ',')
F=$(sbatch --parsable --array="$ARRAY" "$CODE/final.sbatch")
echo "final:   job $F (array $ARRAY, in parallel)"
G=$(sbatch --parsable --dependency=afterany:$F "$CODE/figures.sbatch")
echo "figures: job $G (starts when all final tasks end)"
echo "When done:  ls -lh /path/to/project/final_bundle.tar.gz   -> share that file"
