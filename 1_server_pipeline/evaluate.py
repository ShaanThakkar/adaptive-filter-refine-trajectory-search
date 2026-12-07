"""Step 4: accuracy vs. cost of every search strategy, for one trained run.
   python evaluate.py --dataset porto --measure dtw --dim 64

Uses the exact distance MATRIX to look up exact distances (fast, same numbers as running DTW,
see check_ground_truth.py). Timing is measured separately in bench.py.

Strategies (all return the top-k = 10 trips for each of the 1,000 queries):
  baseline   rank the 6,000 database trips by embedding distance only (ConvTraj as published)
  fixed c    take the top c*k by embedding, re-rank them by exact distance, keep k
  gap rule   (our proposal v1) walk down the embedding ranking from rank k and stop at the first
             big jump d[i+1]/d[i] > t; refine the first m candidates, k+2 <= m <= 50
  radius     (our proposal v2) refine every candidate with d_emb <= (1+eps) * d_emb[k], m <= 50
  calibrated (our proposal v3) radius rule, but eps is chosen on the TRAINING trips
             (never on the test queries) to reach a target HR@k

Output: results/eval_<run>.json and a printed table:  method | avg exact checks per query | HR@k
The method is good if it reaches the HR@k of a big fixed c with FEWER exact checks."""
import os, json, pickle, argparse
import numpy as np
from config import PREP_DIR, RESULTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="porto")
ap.add_argument("--measure", default="dtw")
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--max_cand", type=int, default=50)
ap.add_argument("--emb_metric", default="euclidean", choices=["euclidean", "cosine"])
ap.add_argument("--max_bound", type=int, default=100, help="largest shortlist the bound rule may use")
a = ap.parse_args()
K, MAXC = a.k, a.max_cand
run = f"{a.dataset}_{a.measure}_{a.dim}"
folder = os.path.join(PREP_DIR, a.dataset)
split = json.load(open(os.path.join(folder, "split.json")))
TR, QN = split["train_set"], split["query_set"]


# ---------------------------------------------------------------- helpers
def emb_dist(x, y):
    if a.emb_metric == "cosine":
        x = x / np.linalg.norm(x, axis=1, keepdims=True); y = y / np.linalg.norm(y, axis=1, keepdims=True)
        return 1.0 - x @ y.T
    d = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2.0 * x @ y.T
    return np.sqrt(np.maximum(d, 0.0))


def overlap(pred, true):
    """average share of the true ids that appear in pred (row by row) = HR / recall"""
    return float(np.mean([len(np.intersect1d(p, t)) / len(t) for p, t in zip(pred, true)]))


def refine(emb_rank, exact, budgets):
    """re-rank the first budgets[q] embedding candidates of query q by exact distance, keep K"""
    out = np.empty((len(emb_rank), K), dtype=np.int64)
    for q, m in enumerate(budgets):
        cand = emb_rank[q, :m]
        out[q] = cand[np.argsort(exact[q, cand], kind="stable")[:K]]
    return out


def gap_budgets(d_sorted, t):
    """first big jump after rank K: d[i+1]/d[i] > t  (i counted from 1)."""
    m = np.full(len(d_sorted), MAXC)
    ratio = d_sorted[:, K:MAXC] / np.maximum(d_sorted[:, K - 1:MAXC - 1], 1e-12)   # d[K+1]/d[K] ...
    for q in range(len(d_sorted)):
        hit = np.nonzero(ratio[q] > t)[0]
        if len(hit):
            m[q] = K + hit[0]
    return np.clip(m, K + 2, MAXC)


def radius_budgets(d_sorted, eps):
    """number of candidates within (1+eps) x the k-th embedding distance"""
    lim = d_sorted[:, K - 1:K] * (1.0 + eps)
    m = (d_sorted[:, :MAXC] <= lim).sum(1)
    return np.clip(m, K, MAXC)


# ---------------------------------------------------------------- data
emb = np.load(os.path.join(folder, f"emb_{run}.npy")).astype(np.float32)
exact = np.asarray(pickle.load(open(os.path.join(folder, f"{a.measure}_test_distance_matrix_result"), "rb")), dtype=np.float64)
q_emb, b_emb = emb[TR:TR + QN], emb[TR + QN:]
D = emb_dist(q_emb, b_emb)
emb_rank = np.argsort(D, axis=1, kind="stable")
d_sorted = np.take_along_axis(D, emb_rank[:, :MAXC + 1], axis=1)
true_rank = np.argsort(exact, axis=1, kind="stable")
true_k = true_rank[:, :K]

# ---------------------------------------------------------------- 1. baseline (ConvTraj alone)
res = {"run": run, "emb_metric": a.emb_metric, "k": K, "max_cand": MAXC}
res["baseline"] = {f"HR@{h}": overlap(emb_rank[:, :h], true_rank[:, :h]) for h in (1, 5, 10, 50)}
res["baseline"]["R10@50"] = overlap(emb_rank[:, :50], true_rank[:, :10])
print(f"\n=== {run}  (embedding distance: {a.emb_metric}) ===")
print("Baseline (no refine):", {k: round(v, 4) for k, v in res["baseline"].items()})

# ---------------------------------------------------------------- 2. curves: checks vs HR@k
rows = []
def add(method, param, budgets):
    hr = overlap(refine(emb_rank, exact, budgets), true_k)
    rows.append({"method": method, "param": param, "avg_checks": float(np.mean(budgets)),
                 "median_checks": float(np.median(budgets)), f"HR@{K}": hr})

for c in (1, 2, 3, 4, 5, 6, 8, 10):
    if c * K <= a.max_bound:
        add("fixed", c, np.full(QN, c * K))
for t in (1.01, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0):
    add("gap", t, gap_budgets(d_sorted, t))
for eps in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
    add("radius", eps, radius_budgets(d_sorted, eps))

# ---------------------------------------------------------------- 3. calibrated radius (eps from TRAINING trips only)
cal_path = os.path.join(folder, f"{a.measure}_train_distance_matrix_result")
if os.path.exists(cal_path):
    tr_exact = np.asarray(pickle.load(open(cal_path, "rb")), dtype=np.float64)
    tr_emb = emb[:TR]
    Dt = emb_dist(tr_emb, tr_emb)
    np.fill_diagonal(Dt, np.inf); np.fill_diagonal(tr_exact, np.inf)        # a trip is not its own neighbour
    rank_t = np.argsort(Dt, axis=1, kind="stable")[:, :MAXC + 1]
    ds_t = np.take_along_axis(Dt, rank_t, axis=1)
    true_t = np.argsort(tr_exact, axis=1, kind="stable")[:, :K]
    def hr_train(eps):
        m = radius_budgets(ds_t, eps)
        out = np.array([rank_t[q, :mq][np.argsort(tr_exact[q, rank_t[q, :mq]], kind="stable")[:K]] for q, mq in enumerate(m)])
        return overlap(out, true_t), float(m.mean())
    grid = np.round(np.arange(0.0, 2.01, 0.01), 2)
    res["calibration"] = {}
    for target in (0.90, 0.95, 0.98):
        eps_star, hr_star, chk = grid[-1], None, None
        for e in grid:                                   # HR rises with eps, so the first hit is the smallest eps
            hr_star, chk = hr_train(e)
            if hr_star >= target:
                eps_star = e; break
        reached = hr_star is not None and hr_star >= target
        res["calibration"][str(target)] = {"eps": float(eps_star), "train_HR": hr_star, "train_avg_checks": chk, "reached": reached}
        print(f"calibration target {target}: eps={eps_star}  train HR@{K}={hr_star:.4f}  "
              f"({'reached' if reached else 'NOT reached within max_cand; eps capped'})")
        add(f"calibrated@{target}", float(eps_star), radius_budgets(d_sorted, eps_star))

# ---------------------------------------------------------------- 3b. bound rule (our proposal v4)
# ConvTraj is trained (MSE loss) so that embedding distance ~ exact distance (up to a scale).
# From TRAINING pairs we learn a probabilistic LOWER BOUND:  exact >= s_delta * emb,
# where s_delta = the delta-quantile of exact/emb among near pairs (so it fails only ~delta of the time).
# Query time: refine candidates in embedding order; stop as soon as the lower bound of the NEXT
# candidate is larger than the current k-th best exact distance (it cannot enter the top-k).
# This is classic filter-and-refine pruning (like MBR lower bounds), with a learned bound.
if os.path.exists(cal_path):
    MAXB = a.max_bound
    near = rank_t[:, :min(200, rank_t.shape[1])] if rank_t.shape[1] >= 200 else np.argsort(Dt, axis=1, kind="stable")[:, :200]
    e_pairs = np.take_along_axis(Dt, near, 1).ravel()
    x_pairs = np.take_along_axis(tr_exact, near, 1).ravel()
    ok = (e_pairs > 1e-12) & np.isfinite(x_pairs)
    ratio_pairs = x_pairs[ok] / e_pairs[ok]
    e_sorted = np.take_along_axis(D, emb_rank[:, :MAXB], axis=1)
    ex_sorted = np.take_along_axis(exact, emb_rank[:, :MAXB], axis=1)

    def bound_budgets(slope):
        m = np.empty(QN, dtype=np.int64)
        for q in range(QN):
            mq = K
            while mq < MAXB:
                kth = np.partition(ex_sorted[q, :mq], K - 1)[K - 1]
                if slope * e_sorted[q, mq] > kth:      # next candidate can't beat the current k-th
                    break
                mq += 1
            m[q] = mq
        return m

    res["bound"] = {}
    for delta in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
        slope = float(np.quantile(ratio_pairs, delta))
        res["bound"][str(delta)] = slope
        add(f"bound(max {MAXB})", delta, bound_budgets(slope))

# ---------------------------------------------------------------- 4. is the gap signal informative at all?
ratios = d_sorted[:, K:MAXC] / np.maximum(d_sorted[:, K - 1:MAXC - 1], 1e-12)
res["gap_ratio_percentiles"] = {f"p{p}": float(np.percentile(ratios.max(1), p)) for p in (10, 50, 90, 99)}
res["curve"] = rows

print(f"\n{'method':<18}{'param':>8}{'avg checks':>12}{'median':>8}{'HR@'+str(K):>9}")
for r in rows:
    print(f"{r['method']:<18}{r['param']:>8}{r['avg_checks']:>12.1f}{r['median_checks']:>8.0f}{r['HR@'+str(K)]:>9.4f}")
print("\nLargest jump d[i+1]/d[i] after rank k, per query (percentiles):", {k: round(v, 3) for k, v in res["gap_ratio_percentiles"].items()})
print("If p90 is close to 1.0, the 'big jump' rule with t = 1.5-3 almost never fires (always 50 checks).")
out = os.path.join(RESULTS_DIR, f"eval_{run}_{a.emb_metric}.json")
json.dump(res, open(out, "w"), indent=2)
print("Saved", out)
