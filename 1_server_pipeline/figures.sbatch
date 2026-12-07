#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:45:00
#SBATCH -J ts_figures
#SBATCH -o /path/to/project/scripts/logs/trajsim/figures_%j.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/figures_%j.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

# Figures + FINAL_REPORT.md + final_bundle.tar.gz from every finished model in results/final/
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
python make_figures.py
