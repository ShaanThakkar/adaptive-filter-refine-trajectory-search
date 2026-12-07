#!/bin/bash
# =====================================================================
# 00_setup.sh  — run ONCE on the LOGIN node (it needs internet).
#   cd /path/to/project/code && bash 00_setup.sh   (unzip this kit into Final_Project/code first)
# What it does:
#   1. makes a short path without spaces (fp -> your Final_Project folder)
#   2. creates the conda env "trajsim" with every package we need
#   3. clones ConvTraj, SIMformer and TrajSimiMeasures into repos/
#   4. downloads SIMformer's Porto + GeoLife 10K data into data/raw/
# =====================================================================
set -e

REAL="/path/to/project"   # your folder (has a space!)
PROJ="/path/to/project"                               # short link without spaces

# ---- 1. short link: spaces in paths break SLURM -o/-e and many scripts
if [ ! -e "$PROJ" ]; then ln -s "$REAL" "$PROJ"; fi
cd "$PROJ"
mkdir -p repos data/raw data/prepared results logs
echo "Project folder: $PROJ  ->  $REAL"

# ---- 2. conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^trajsim "; then
    conda create -y -n trajsim python=3.10
fi
conda activate trajsim
# Your account has an extra pip index (pypi.ngc.nvidia.com) that this node cannot reach.
# Ignore every pip config file / pip env variable for this install:
export PIP_CONFIG_FILE=/dev/null
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL
pip install -q torch --index-url https://download.pytorch.org/whl/cu121 \
  || pip install -q torch          # fallback: PyPI build (also includes CUDA)
pip install -q numpy scipy pandas matplotlib scikit-learn hnswlib faiss-cpu numba gdown tqdm
python -c "import torch, numba, hnswlib, sklearn; print('torch', torch.__version__, '| cuda build', torch.version.cuda)"

# ---- 3. code from GitHub
cd "$PROJ/repos"
[ -d ConvTraj ]         || git clone -q https://github.com/Proudc/ConvTraj.git
[ -d SIMformer ]        || git clone -q https://github.com/SUSTC-ChuangYANG/SIMformer.git
[ -d TrajSimiMeasures ] || git clone -q https://github.com/changyanchuan/TrajSimiMeasures.git
echo "Repos: $(ls)"

# ---- 4. data (SIMformer processed 10K sets: trajectories + exact DTW / Hausdorff / Frechet matrices)
cd "$PROJ/data/raw"
python - <<'PY'
import os, gdown
folders = {
    "porto":   "https://drive.google.com/drive/folders/1iLregjyCcIQmy-LC9dZlwHdSMogxy9kD",
    "geolife": "https://drive.google.com/drive/folders/1Wz4Qjhpuzxi8yd0YZwi9m8N6im5NqhcZ",
}
for name, url in folders.items():
    os.makedirs(name, exist_ok=True)
    if any(f.endswith(".pkl") for f in os.listdir(name)):
        print(name, "already downloaded:", sorted(os.listdir(name))); continue
    gdown.download_folder(url, output=name, quiet=False)
    print(name, "->", sorted(os.listdir(name)))
PY
du -sh "$PROJ"/data/raw/*
echo "Setup done. Next: python code/prepare_data.py && python code/patch_convtraj.py"
