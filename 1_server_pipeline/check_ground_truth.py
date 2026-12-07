"""Step 0 sanity check (run BEFORE trusting any refine result):
does OUR exact DTW / Frechet give the same numbers as the SIMformer matrices?
If not, the refine step would re-rank with a different distance than the one we grade against.
   python check_ground_truth.py --dataset porto --measure dtw"""
import os, glob, pickle, argparse, time
import numpy as np
from config import RAW_DIR, MEASURE_FILES
from exact_dist import DIST, to_arrays

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="porto")
ap.add_argument("--measure", default="dtw", choices=list(DIST))
ap.add_argument("--pairs", type=int, default=300)
a = ap.parse_args()

raw = os.path.join(RAW_DIR, a.dataset)
trajs = to_arrays(pickle.load(open(sorted(glob.glob(f"{raw}/*_coord_*.pkl"))[0], "rb")))
mat = pickle.load(open(sorted(glob.glob(f"{raw}/{MEASURE_FILES[a.measure]}"))[0], "rb"))
rng = np.random.default_rng(0)
f = DIST[a.measure]
f(trajs[0], trajs[1])                      # compile once
pairs = rng.integers(0, len(trajs), size=(a.pairs, 2))
t0 = time.time()
ours = np.array([f(trajs[i], trajs[j]) for i, j in pairs])
per_pair_us = (time.time() - t0) / a.pairs * 1e6
truth = np.array([mat[i][j] for i, j in pairs], dtype=np.float64)
rel = np.abs(ours - truth) / np.maximum(np.abs(truth), 1e-12)
print(f"{a.dataset} {a.measure}: {a.pairs} random pairs")
print(f"  max relative error = {rel.max():.2e}   median = {np.median(rel):.2e}")
print(f"  example ours vs matrix: {ours[:3]} vs {truth[:3]}")
print(f"  time per exact distance: {per_pair_us:.1f} microseconds")
print("  MATCH ✔" if rel.max() < 1e-4 else "  MISMATCH ✘  -> tell Claude the numbers above (different DTW variant or coordinates)")
