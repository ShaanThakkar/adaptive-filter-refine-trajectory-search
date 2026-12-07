"""Step 5: TIME the pipeline on CPU. Each --part can run as its own SLURM job (in parallel).
   python bench.py --dataset porto --measure dtw --dim 64 --part brute
   parts:  brute     exact kNN over embeddings (numpy)            -> query ms, recall = 1
           balltree  exact kNN with a Ball-tree (scikit-learn)    -> build s, query ms, recall@10/@50
           hnsw      approximate kNN with HNSW (hnswlib)          -> build s, query ms, recall@10/@50
           refine    real exact DTW/Frechet on the shortlist      -> ms per query for fixed c=2, c=5, radius(eps)
           fullscan  exact DTW against the whole database         -> ms per query (what we avoid)
           all       everything above, one after another
Output: results/bench_<run>_<part>.json   (summarize.py collects them into one table)"""
import os, json, time, pickle, argparse
import numpy as np
from config import PREP_DIR, RESULTS_DIR
from exact_dist import DIST, to_arrays

PARTS = ["brute", "balltree", "hnsw", "refine", "fullscan"]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="porto")
ap.add_argument("--measure", default="dtw")
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--part", default="all", choices=PARTS + ["all"])
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--max_cand", type=int, default=50)
ap.add_argument("--eps", type=float, default=None,
                help="radius rule eps; default = the calibrated@0.95 eps from evaluate.py (else 0.15)")
ap.add_argument("--hnsw_ef", type=int, default=100)
ap.add_argument("--full_scan_queries", type=int, default=20, help="queries used to time an exact full scan")
ap.add_argument("--threads", type=int, default=1, help="1 = fair single-thread timing")
a = ap.parse_args()
K, MAXC = a.k, a.max_cand
run = f"{a.dataset}_{a.measure}_{a.dim}"
folder = os.path.join(PREP_DIR, a.dataset)
split = json.load(open(os.path.join(folder, "split.json")))
TR, QN = split["train_set"], split["query_set"]

emb = np.load(os.path.join(folder, f"emb_{run}.npy")).astype(np.float32)
q_emb, b_emb = emb[TR:TR + QN], emb[TR + QN:]


def per_query_ms(seconds):
    return 1000.0 * seconds / QN


def brute_topk():
    d2 = (q_emb ** 2).sum(1)[:, None] + (b_emb ** 2).sum(1)[None, :] - 2 * q_emb @ b_emb.T
    idx = np.argsort(d2, axis=1, kind="stable")[:, :MAXC]
    return idx, np.sqrt(np.maximum(np.take_along_axis(d2, idx, 1), 0))


def recall(idx, ref, n):
    return float(np.mean([len(np.intersect1d(i[:n], r[:n])) / n for i, r in zip(idx, ref)]))


def part_brute():
    t0 = time.time(); brute_topk(); q = time.time() - t0
    return {"build_s": 0.0, "query_ms": per_query_ms(q), "recall@10": 1.0, "recall@50": 1.0}


def part_balltree():
    from sklearn.neighbors import BallTree
    ref, _ = brute_topk()
    t0 = time.time(); bt = BallTree(b_emb, leaf_size=40); build = time.time() - t0
    t0 = time.time(); _, idx = bt.query(q_emb, k=MAXC); q = time.time() - t0
    return {"build_s": build, "query_ms": per_query_ms(q), "recall@10": recall(idx, ref, 10), "recall@50": recall(idx, ref, 50)}


def part_hnsw():
    import hnswlib
    ref, _ = brute_topk()
    t0 = time.time()
    hn = hnswlib.Index(space="l2", dim=b_emb.shape[1]); hn.init_index(max_elements=len(b_emb), ef_construction=200, M=16)
    hn.add_items(b_emb, np.arange(len(b_emb)), num_threads=a.threads); build = time.time() - t0
    hn.set_ef(max(a.hnsw_ef, MAXC)); hn.set_num_threads(a.threads)
    t0 = time.time(); idx, _ = hn.knn_query(q_emb, k=MAXC); q = time.time() - t0
    return {"build_s": build, "query_ms": per_query_ms(q), "recall@10": recall(idx, ref, 10),
            "recall@50": recall(idx, ref, 50), "ef": a.hnsw_ef, "M": 16}


def load_trajs():
    trajs = to_arrays(pickle.load(open(os.path.join(folder, "traj_list"), "rb")))
    f = DIST[a.measure]
    f(trajs[TR], trajs[TR + QN])                               # compile numba once (not timed)
    return trajs[TR:TR + QN], trajs[TR + QN:], f


def pick_eps():
    if a.eps is not None:
        return a.eps
    p = os.path.join(RESULTS_DIR, f"eval_{run}_euclidean.json")
    if os.path.exists(p):
        cal = json.load(open(p)).get("calibration", {}).get("0.95")
        if cal and cal.get("reached"):
            return cal["eps"]
    return 0.15


def part_refine():
    q_traj, b_traj, f = load_trajs()
    idx, dist = brute_topk()
    eps = pick_eps()
    radius_m = np.clip((dist <= dist[:, K - 1:K] * (1 + eps)).sum(1), K, MAXC)

    def time_refine(budgets):
        t0 = time.time()
        for qi, m in enumerate(budgets):
            ex = np.array([f(q_traj[qi], b_traj[j]) for j in idx[qi, :m]])
            _ = idx[qi, :m][np.argsort(ex)[:K]]
        return per_query_ms(time.time() - t0)

    return {"fixed_c2": {"avg_checks": 2 * K, "ms_per_query": time_refine(np.full(QN, 2 * K))},
            "fixed_c5": {"avg_checks": 5 * K, "ms_per_query": time_refine(np.full(QN, 5 * K))},
            "radius": {"eps": eps, "avg_checks": float(radius_m.mean()), "ms_per_query": time_refine(radius_m)}}


def part_fullscan():
    q_traj, b_traj, f = load_trajs()
    nq = min(a.full_scan_queries, QN)
    t0 = time.time()
    for qi in range(nq):
        _ = np.array([f(q_traj[qi], b) for b in b_traj])
    return {"ms_per_query": 1000 * (time.time() - t0) / nq, "checks": len(b_traj), "queries_timed": nq}


FUN = {"brute": part_brute, "balltree": part_balltree, "hnsw": part_hnsw, "refine": part_refine, "fullscan": part_fullscan}
for p in (PARTS if a.part == "all" else [a.part]):
    t0 = time.time()
    out = {"run": run, "part": p, "k": K, "max_cand": MAXC, "threads": a.threads,
           "host": os.uname().nodename, "result": FUN[p]()}
    out["wall_s"] = time.time() - t0
    path = os.path.join(RESULTS_DIR, f"bench_{run}_{p}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2)); print("Saved", path)
