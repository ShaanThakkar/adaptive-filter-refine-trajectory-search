"""Step 1: convert SIMformer's 10K data into the files ConvTraj reads.
   python prepare_data.py                 (both datasets, DTW + Frechet)
For each dataset it writes into data/prepared/<name>/ :
   traj_list                               list of trajectories, each a list of [lon, lat]
   <measure>_train_distance_matrix_result  3000 x 3000   (training trips vs training trips)
   <measure>_test_distance_matrix_result   1000 x 6000   (queries vs database)
   split.json                              split sizes + map grid size
Same logic as the Week-1 Colab notebook."""
import os, json, glob, pickle, argparse
import numpy as np
from config import RAW_DIR, PREP_DIR, N_TRAIN, N_QUERY, MEASURE_FILES

MAX_GRID = 256          # largest image side ConvTraj will draw (memory limit)
DEFAULT_GRID = 0.002    # ConvTraj's own grid cell size (degrees)


def find_one(folder, pattern):
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} in {folder}")
    return hits[0]


def prepare(name, measures):
    raw, out = os.path.join(RAW_DIR, name), os.path.join(PREP_DIR, name)
    os.makedirs(out, exist_ok=True)
    split_path = os.path.join(out, "split.json")
    needed = [os.path.join(out, "traj_list")] + [os.path.join(out, f"{m}_{p}_distance_matrix_result")
                                                  for m in measures for p in ("train", "test")]
    if os.path.exists(split_path) and all(os.path.exists(p) for p in needed):
        print(f"{name}: already prepared ->", json.load(open(split_path)))
        return

    trajs = pickle.load(open(find_one(raw, "*_coord_*.pkl"), "rb"))
    trajs = [np.asarray(t, dtype=np.float64)[:, :2].tolist() for t in trajs]
    n = len(trajs)
    lengths = np.array([len(t) for t in trajs])
    pts = np.concatenate([np.asarray(t) for t in trajs])
    lon_span, lat_span = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
    grid = max(DEFAULT_GRID, max(lon_span, lat_span) / (MAX_GRID - 1))
    print(f"{name}: {n} trajectories, length min/mean/max = {lengths.min()}/{lengths.mean():.1f}/{lengths.max()}")
    print(f"  grid cell = {grid:.5f} deg -> image about {int(lon_span/grid)+1} x {int(lat_span/grid)+1}")
    pickle.dump(trajs, open(os.path.join(out, "traj_list"), "wb"))

    q0, q1 = N_TRAIN, N_TRAIN + N_QUERY
    for m in measures:
        mat = np.asarray(pickle.load(open(find_one(raw, MEASURE_FILES[m]), "rb")), dtype=np.float32)
        assert mat.shape == (n, n), f"{m} matrix shape {mat.shape}, expected {(n, n)}"
        pickle.dump(mat[:N_TRAIN, :N_TRAIN].copy(), open(os.path.join(out, f"{m}_train_distance_matrix_result"), "wb"), protocol=4)
        pickle.dump(mat[q0:q1, q1:].copy(), open(os.path.join(out, f"{m}_test_distance_matrix_result"), "wb"), protocol=4)
        print(f"  {m}: train {N_TRAIN}x{N_TRAIN}, test {N_QUERY}x{n - q1}")
        del mat
    split = {"train_set": N_TRAIN, "query_set": N_QUERY, "base_set": n - q1, "n_total": n,
             "grid_size": grid, "measures": list(measures)}
    json.dump(split, open(split_path, "w"), indent=2)
    print("  ", split)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["porto", "geolife"])
    ap.add_argument("--measures", nargs="+", default=["dtw", "frechet"])
    a = ap.parse_args()
    for d in a.datasets:
        prepare(d, a.measures)
