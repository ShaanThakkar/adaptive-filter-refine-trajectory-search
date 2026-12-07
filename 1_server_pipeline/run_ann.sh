#!/bin/bash
# =====================================================================================
# run_ann.sh — the ANN study (models are already trained). Run on the LOGIN node:
#     bash /path/to/project/scripts/run_ann.sh
#   ann (5 jobs in parallel, one per model)  ->  ann summary (after all 5)
#   result to share: /path/to/project/ann_bundle.tar.gz
# Options:  ONLY="0 3" bash run_ann.sh     SUM_ONLY=1 bash run_ann.sh (only redo the summary)
# =====================================================================================
set -e
CODE=/path/to/project/code
mkdir -p /path/to/project/scripts/logs/trajsim
if [ "${SUM_ONLY:-0}" = "1" ]; then echo "summary: job $(sbatch --parsable "$CODE/ann_summary.sbatch")"; exit 0; fi
ARRAY=$(echo ${ONLY:-"0 1 2 3 4"} | tr ' ' ',')
A=$(sbatch --parsable --array="$ARRAY" "$CODE/ann.sbatch")
echo "ann:     job $A (array $ARRAY, in parallel)"
S=$(sbatch --parsable --dependency=afterany:$A "$CODE/ann_summary.sbatch")
echo "summary: job $S (starts when all ann tasks end)"
echo "When done:  ls -lh /path/to/project/ann_bundle.tar.gz   -> share that file"
