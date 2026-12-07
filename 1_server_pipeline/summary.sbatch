#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:15:00
#SBATCH -J ts_summary
#SBATCH -o /path/to/project/scripts/logs/trajsim/summary_%j.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/summary_%j.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
python summarize.py
