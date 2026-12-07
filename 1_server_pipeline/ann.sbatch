#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J ts_ann
#SBATCH -o /path/to/project/scripts/logs/trajsim/ann_%A_%a.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/ann_%A_%a.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

#SBATCH --array=0-4
# ANN study: one array task = one trained model.
# Filters: exact kNN (reference) + FAISS IVF nprobe 1..64 + HNSW normal and weak graphs.
# Rules: ConvTraj alone, fixed, v3 radius, v5, v6-lite, oracle. CPU work only; single-thread timing.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
RUNS=("porto dtw 64" "porto dtw 256" "porto frechet 64" "geolife dtw 64" "geolife frechet 64")
read D M DIM <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $D $M $DIM on $(hostname)  $(lscpu | grep 'Model name')"
python experiments.py --dataset $D --measure $M --dim $DIM --ann
