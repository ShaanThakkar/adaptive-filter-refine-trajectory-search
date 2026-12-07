#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -J ts_eval
#SBATCH -o /path/to/project/scripts/logs/trajsim/eval_%A_%a.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/eval_%A_%a.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =FAIL

#SBATCH --array=0-4
# Evaluate ONE trained run; each array task is one piece, all 5 run in parallel.
#   needs DATASET, MEASURE, DIM   (run_all.sh passes them with --export)
#   0 = accuracy (evaluate.py, Euclidean + cosine) then refine timing   1 = brute force
#   2 = Ball-tree   3 = HNSW   4 = exact full scan
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # fair single-thread timing
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
ARGS="--dataset $DATASET --measure $MEASURE --dim $DIM"
echo "Task $SLURM_ARRAY_TASK_ID: $ARGS on $(hostname)"
case $SLURM_ARRAY_TASK_ID in
  0) python evaluate.py $ARGS --emb_metric euclidean
     python evaluate.py $ARGS --emb_metric cosine
     python bench.py $ARGS --part refine ;;
  1) python bench.py $ARGS --part brute ;;
  2) python bench.py $ARGS --part balltree ;;
  3) python bench.py $ARGS --part hnsw ;;
  4) python bench.py $ARGS --part fullscan ;;
esac
