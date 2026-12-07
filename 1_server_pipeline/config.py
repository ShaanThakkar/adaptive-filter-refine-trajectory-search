"""Shared paths and settings. Every script imports this file.
Change PROJ here (or set the env variable FP_PROJ) if your folder moves."""
import os

PROJ         = os.environ.get("FP_PROJ", "/path/to/project")   # link to ".../Spatial Database/Final_Project"
CONVTRAJ_DIR = f"{PROJ}/repos/ConvTraj"
RAW_DIR      = f"{PROJ}/data/raw"         # SIMformer downloads (one folder per dataset)
PREP_DIR     = f"{PROJ}/data/prepared"    # ConvTraj-format data, models, embeddings
RESULTS_DIR  = f"{PROJ}/results"

# Split used by ConvTraj: first 3,000 = training, next 1,000 = queries, the rest (6,000) = database
N_TRAIN, N_QUERY = 3000, 1000

# ConvTraj measure name -> SIMformer matrix file
MEASURE_FILES = {"dtw": "dis_matrix_dtw_*.pkl", "frechet": "dis_matrix_dfrec_*.pkl", "haus": "dis_matrix_haus_*.pkl"}

for _p in (RAW_DIR, PREP_DIR, RESULTS_DIR):
    os.makedirs(_p, exist_ok=True)
