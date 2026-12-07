#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p 
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J ts_analyze
#SBATCH -o /path/to/project/scripts/logs/trajsim/analyze_%j.out
#SBATCH -e /path/to/project/scripts/logs/trajsim/analyze_%j.err
#SBATCH -A 
#SBATCH --oversubscribe
#SBATCH =END,FAIL

# Full data/embedding analysis for every dataset and every trained model -> analysis_bundle.tar.gz
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate trajsim
cd /path/to/project/code
python analyze_data.py
