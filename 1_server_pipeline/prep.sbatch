#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 01:00:00
#SBATCH -J ts_prep
#SBATCH -o /path/to/project/scripts/logs/trajsim/prep_%j.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/prep_%j.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

# Prepare data, patch ConvTraj, and check our exact distances against the ground truth.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
python prepare_data.py
python patch_convtraj.py
for D in porto geolife; do for M in dtw frechet; do
    python check_ground_truth.py --dataset $D --measure $M
done; done
