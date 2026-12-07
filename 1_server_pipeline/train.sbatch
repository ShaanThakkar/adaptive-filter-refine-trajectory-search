#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 10
#SBATCH --mem=50G
#SBATCH -t 08:00:00
#SBATCH -J ts_train
#SBATCH -o /path/to/project/scripts/logs/trajsim/train_%A_%a.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/train_%A_%a.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

#SBATCH --array=0-4
# One array task = one ConvTraj model (5 GPUs in parallel).
RUNS=("porto dtw 64" "porto dtw 256" "porto frechet 64" "geolife dtw 64" "geolife frechet 64")
read DATASET MEASURE DIM <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET $MEASURE $DIM on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python train_run.py --dataset "$DATASET" --measure "$MEASURE" --dim "$DIM" --epochs 200
