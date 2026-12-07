"""FINAL EXPERIMENTS for one trained model: every filter x every rule, all with the same protocol.
   python experiments.py --dataset porto --measure dtw --dim 64

Task: for each of the 1,000 queries return the top-k (k = 10) trips under the EXACT distance.

FILTERS (how the candidate list is produced from the embeddings)
  brute     exact kNN over all embeddings (numpy, float64)
  balltree  exact kNN with a Ball-tree index (scikit-learn)
  hnsw      approximate kNN (ANN) with an HNSW graph (hnswlib, run in a separate process)

RULES (how many candidates m_q of that list are re-checked with the exact distance)
  convtraj   m = k, no exact check at all                 (the published method; BASELINE 1)
  fixed      m = c*k, same for every query                (standard filter-and-refine; BASELINE 2)
  v1 gap     stop at the first jump d[i+1]/d[i] > t        (original proposal)
  v2 radius  every candidate with d <= (1+eps) d[k]
  v3 radius  same, eps chosen to reach a target accuracy
  v4 bound   learned lower bound exact >= s*emb; stop when the next candidate cannot enter the top-k
  v5 learned budget (decide ONCE): a model predicts m_q from 17 query-time clues
  v6 learned stopping (decide in ROUNDS of 10): after every round a model predicts
             "are all true top-k already found?" and stops when confident
  oracle     the smallest m that contains all true top-k (needs the answer; upper bound only)

PROTOCOL: 5-fold cross-validation over the 1,000 queries. A model / parameter is always learned
on 4 folds and applied to the 5th, so no query ever helps choose its own budget.
"@target" rows (0.95 / 0.98 / 0.99): the parameter of every method is chosen on the training
folds to reach that HR@10, then measured on the held-out fold  ->  fair head-to-head comparison.

ANN STUDY (--ann): brute force (reference) + FAISS IVF-Flat with nprobe 1..64 (real approximate search:
only nprobe of nlist clusters are scanned) + HNSW with a normal graph and weak graphs (small M, low
ef_construction). Rules: ConvTraj alone, fixed, v2/v3 radius, v5, v6-lite, oracle. Reports filter recall vs
brute force, the HR ceiling of the list (share of true top-10 present at all), filter time, final HR@10,
checks and measured time. Outputs go to results/ann/<run>/ so the main results are not touched.

Outputs in results/final/<run>/ (or results/ann/<run>/ with --ann):
  curves.csv     filter, method, param, avg_checks, median_checks, HR@10, share_perfect
  fixed_curve.csv  fixed budget at EVERY m (filter, m, avg_checks, HR@10): used for same-accuracy savings
  targets.csv    filter, method, target, HR@10, avg_checks, est_ms, measured_ms
  per_query.csv  per query (brute filter): needed budget, chosen budgets, hits, clues
  timing.json, importance.json, candidates_brute.npz (for the figures)"""
import os, sys, json, time, pickle, argparse, subprocess, warnings
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from config import PREP_DIR, RESULTS_DIR, PROJ
from exact_dist import DIST, to_arrays

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="porto")
ap.add_argument("--measure", default="dtw")
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--cap", type=int, default=300, help="largest shortlist any rule may use")
ap.add_argument("--step", type=int, default=10, help="round size for v6")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--hnsw_ef", type=int, default=200)
ap.add_argument("--hnsw_M", type=int, default=16)
ap.add_argument("--ann", action="store_true", help="ANN study: brute + FAISS IVF sweep + normal/weak HNSW")
ap.add_argument("--ivf_nlist", type=int, default=64)
ap.add_argument("--nprobe", default="1,2,4,8,16,32,64")
ap.add_argument("--hnsw_configs", default="16:200,8:40,4:16,2:8", help="M:ef_construction pairs for --ann")
a = ap.parse_args()
FULL = not a.ann                     # FULL = every rule (incl. v1, v4, v6 trees); --ann runs fixed, v3, v5, v6-lite
K, CAP, STEP = a.k, a.cap, a.step
TARGETS = (0.95, 0.98, 0.99)
run = f"{a.dataset}_{a.measure}_{a.dim}"
folder = os.path.join(PREP_DIR, a.dataset)
OUT = os.path.join(RESULTS_DIR, "ann" if a.ann else "final", run); os.makedirs(OUT, exist_ok=True)
split = json.load(open(os.path.join(folder, "split.json")))
TR, QN = split["train_set"], split["query_set"]
T0 = time.time()
print(f"===== {run} =====", flush=True)

# ------------------------------------------------------------------ data
emb_path = os.path.join(folder, f"emb_{run}.npy")
emb = np.load(emb_path).astype(np.float64)
qe, be = emb[TR:TR + QN], emb[TR + QN:]
NB = len(be)
CAP = min(CAP, NB)
exact = np.asarray(pickle.load(open(os.path.join(folder, f"{a.measure}_test_distance_matrix_result"), "rb")), dtype=np.float64)
trajs = to_arrays(pickle.load(open(os.path.join(folder, "traj_list"), "rb")))
q_traj, b_traj = trajs[TR:TR + QN], trajs[TR + QN:]
fdist = DIST[a.measure]; fdist(q_traj[0], b_traj[0])            # compile once
true_k = np.argsort(exact, axis=1, kind="stable")[:, :K]
lat0 = float(np.mean(np.concatenate(q_traj[:200])[:, 1]))

def geo_feats(t):
    p = np.c_[t[:, 0] * 111.32 * np.cos(np.radians(lat0)), t[:, 1] * 110.57]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); path = seg.sum()
    return len(t), path, np.linalg.norm(p[-1] - p[0]) / max(path, 1e-9)
GEO = np.array([geo_feats(t) for t in q_traj])                  # len_points, path_km, straightness

# ------------------------------------------------------------------ filters -> candidate lists
filters, timing = {}, {"run": run, "threads": a.threads}
t0 = time.time()
d2 = (qe ** 2).sum(1)[:, None] + (be ** 2).sum(1)[None, :] - 2 * qe @ be.T
bi = np.argpartition(d2, CAP - 1, axis=1)[:, :CAP]
bd = np.take_along_axis(d2, bi, 1); o = np.argsort(bd, axis=1, kind="stable")
bi = np.take_along_axis(bi, o, 1); bd = np.sqrt(np.maximum(np.take_along_axis(bd, o, 1), 0))
filters["brute"] = {"idx": bi, "dist": bd, "query_ms": 1000 * (time.time() - t0) / QN, "build_s": 0.0}

HERE = os.path.dirname(os.path.abspath(__file__))
hn_out = os.path.join(OUT, "_hnsw.npz")
if FULL:
    t0 = time.time(); bt = BallTree(be, leaf_size=40); build = time.time() - t0
    t0 = time.time(); dd, ii = bt.query(qe, k=CAP); qms = 1000 * (time.time() - t0) / QN
    filters["balltree"] = {"idx": ii, "dist": dd, "query_ms": qms, "build_s": build}
    r = subprocess.run([sys.executable, os.path.join(HERE, "hnsw_worker.py"), emb_path,
                        str(TR), str(QN), str(CAP), str(a.hnsw_ef), str(a.hnsw_M), str(a.threads), hn_out],
                       capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(hn_out):
        z = np.load(hn_out)
        filters["hnsw"] = {"idx": z["idx"], "dist": z["dist"], "query_ms": float(z["query_ms"]), "build_s": float(z["build_s"])}
    else:
        timing["hnsw_error"] = (r.stderr or r.stdout)[-500:] + f" (exit {r.returncode})"
        print("HNSW failed:", timing["hnsw_error"], flush=True)
else:
    def ann_filter(name, kind, params):
        out = os.path.join(OUT, f"_{name}.npz")
        r = subprocess.run([sys.executable, os.path.join(HERE, "ann_worker.py"), kind, emb_path, str(TR), str(QN), str(CAP),
                            str(a.threads), out, json.dumps(params)], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(out):
            z = np.load(out)
            filters[name] = {"idx": z["idx"], "dist": z["dist"], "query_ms": float(z["query_ms"]), "build_s": float(z["build_s"]),
                             "kind": kind, "params": params}
            os.remove(out)
        else:
            timing.setdefault("errors", {})[name] = (r.stderr or r.stdout)[-400:] + f" (exit {r.returncode})"
        print(f"  filter {name}: {'ok' if name in filters else 'FAILED ' + timing['errors'][name][-200:]}", flush=True)
    for npb in [int(v) for v in a.nprobe.split(",")]:
        ann_filter(f"ivf_np{npb}", "ivf", {"nlist": a.ivf_nlist, "nprobe": npb})
    for cfg in a.hnsw_configs.split(","):
        M_, efc = map(int, cfg.split(":"))
        ann_filter(f"hnsw_M{M_}_efc{efc}", "hnsw", {"M": M_, "efc": efc, "ef": CAP})

def recall_vs_brute(idx, n):
    return float(np.mean([len(np.intersect1d(x[:n], y[:n])) / n for x, y in zip(idx, filters["brute"]["idx"])]))
for f, v in filters.items():
    present = np.array([np.isin(true_k[q], v["idx"][q]).mean() for q in range(QN)])
    timing[f] = {"query_ms": v["query_ms"], "build_s": v["build_s"],
                 "index_recall@10": recall_vs_brute(v["idx"], 10), "index_recall@50": recall_vs_brute(v["idx"], 50),
                 f"index_recall@{CAP}": recall_vs_brute(v["idx"], CAP),
                 "list_len_mean": float((v["idx"] >= 0).sum(1).mean()),
                 "hr_ceiling": float(present.mean()),            # best HR@10 any refine rule can reach on this list
                 **({"kind": v["kind"], "params": v["params"]} if "kind" in v else {})}

# per-check cost of the exact distance (on real candidate pairs)
rng = np.random.default_rng(0)
qs, ps = rng.integers(0, QN, 3000), rng.integers(0, CAP, 3000)
t0 = time.time()
for q, p in zip(qs, ps):
    fdist(q_traj[q], b_traj[filters["brute"]["idx"][q, p]])
timing["exact_check_us"] = 1e6 * (time.time() - t0) / len(qs)
t0 = time.time()
for q in range(20):
    for b in b_traj:
        fdist(q_traj[q], b)
timing["exact_scan_ms"] = 1000 * (time.time() - t0) / 20
print(f"filters ready ({time.time() - T0:.0f}s): exact check {timing['exact_check_us']:.1f} us, exact scan {timing['exact_scan_ms']:.1f} ms", flush=True)

# ------------------------------------------------------------------ helpers
FOLD = np.arange(QN) % a.folds
np.random.default_rng(42).shuffle(FOLD)

def positions(idx):
    """budget needed to catch each true neighbour (sorted), CAP+1 if not in the list"""
    pos = np.full((QN, K), CAP + 1, dtype=np.int64)
    for q in range(QN):
        where = {int(c): i + 1 for i, c in enumerate(idx[q])}
        pos[q] = sorted(where.get(int(t), CAP + 1) for t in true_k[q])
    return pos

def hr(pos, m, rows=None):
    rows = np.arange(QN) if rows is None else rows
    return float(np.mean((pos[rows] <= np.asarray(m)[:, None]).sum(1) / K)) if len(rows) else np.nan

def perfect(pos, m):
    return float(np.mean(pos[:, K - 1] <= m))

def gap_m(E, t):
    ratio = E[:, K:] / np.maximum(E[:, K - 1:-1], 1e-12)
    m = np.full(QN, min(50, CAP))
    for q in range(QN):
        h = np.nonzero(ratio[q, :50 - K] > t)[0]
        if len(h): m[q] = K + h[0]
    return np.clip(m, K + 2, min(50, CAP))

def radius_m(E, eps):
    return np.clip((E <= E[:, K - 1:K] * (1 + eps)).sum(1), K, CAP)

def bound_m(E, X, slope, queries=None):
    m = np.full(QN, CAP, dtype=np.int64)
    for q in (range(QN) if queries is None else queries):
        mq = K
        while mq < CAP:
            if slope * E[q, mq] > np.partition(X[q, :mq], K - 1)[K - 1]:
                break
            mq += 1
        m[q] = mq
    return m

def static_feats(E, X):
    x10 = np.sort(X[:, :K], 1)
    e = E
    F = np.c_[GEO,
              e[:, 0], e[:, K - 1], e[:, min(49, CAP - 1)],
              e[:, K - 1] / np.maximum(e[:, 0], 1e-12), e[:, min(49, CAP - 1)] / np.maximum(e[:, K - 1], 1e-12),
              np.std(e[:, K - 1:50], 1) / np.maximum(np.mean(e[:, K - 1:50], 1), 1e-12),
              e[:, min(99, CAP - 1)] / np.maximum(e[:, K - 1], 1e-12),
              x10[:, 0], x10[:, -1], x10[:, -1] / np.maximum(e[:, K - 1], 1e-12),
              np.std(X[:, :K], 1) / np.maximum(np.mean(X[:, :K], 1), 1e-12), x10[:, -1] / np.maximum(x10[:, 0], 1e-12),
              np.array([np.corrcoef(E[q, :K], X[q, :K])[0, 1] if np.std(X[q, :K]) > 0 else 0 for q in range(QN)])]
    names = ["len_points", "path_km", "straightness", "e1", "e10", "e50", "e10/e1", "crowd e50/e10", "spread e10..e50",
             "crowd e100/e10", "x_min(first10)", "x_kth(first10)", "surprise x_kth/e10", "x_spread(first10)",
             "x_kth/x_min", "agree(e,x first10)", ]
    return np.nan_to_num(F), names

CHECKS = np.arange(K, CAP, STEP)                                 # decision points of v6

def round_feats(E, X, Fs):
    """one row per (query, checkpoint m): what v6 knows after m exact checks"""
    rows, qid, mm = [], [], []
    r0 = np.sort(X[:, :K], 1)[:, -1] / np.maximum(E[:, K - 1], 1e-12)       # this query's own exact/emb scale
    for q in range(QN):
        prev = None
        for m in CHECKS:
            order = np.argsort(X[q, :m], kind="stable")[:K]
            kth = X[q, order[-1]]
            deepest = order.max() + 1
            newin = int((order >= m - STEP).sum()) if m > K else K
            cur = set(order.tolist())
            changed = K if prev is None else len(cur - prev)
            prev = cur
            nxt = E[q, m] if m < CAP else E[q, -1]
            rows.append([m / K, nxt / max(E[q, K - 1], 1e-12), r0[q] * nxt / max(kth, 1e-12),
                         deepest / m, newin, changed, kth / max(X[q, order[0]], 1e-12), *Fs[q]])
            qid.append(q); mm.append(m)
    return np.nan_to_num(np.array(rows)), np.array(qid), np.array(mm)

ROUND_NAMES = ["m/k", "next e/e10", "bound ratio", "deepest/m", "new in last round", "top-k changed", "x_kth/x_1"]

# ------------------------------------------------------------------ learned models (cross-validated)
def fit_v5(F, y, rows):
    g = GradientBoostingRegressor(loss="quantile", alpha=0.8, n_estimators=200, max_depth=3, random_state=0)
    return g.fit(F[rows], y[rows])

def fit_v6(R, lab, rows_mask):
    c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
    return c.fit(R[rows_mask], lab[rows_mask])

class V6Lite:
    """v6-lite: same rounds and clues, but a logistic regression -> one decision = one dot product (microseconds)"""
    def fit(self, R, y):
        Z = np.sign(R) * np.log1p(np.abs(R)); self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1.0, max_iter=3000).fit((Z - self.mu) / self.sd, y)
        self.w, self.b = lr.coef_[0] / self.sd, lr.intercept_[0] - (lr.coef_[0] * self.mu / self.sd).sum()
        return self
    def predict_proba1(self, R):
        z = (np.sign(R) * np.log1p(np.abs(R))) @ self.w + self.b
        return 1 / (1 + np.exp(-z))

def fit_v6L(R, lab, rows_mask):
    return V6Lite().fit(R[rows_mask], lab[rows_mask])

def v6_budget(p_done, tau, queries):
    """stop at the first checkpoint where P(all true top-k found) >= tau; CAP if never"""
    P = p_done.reshape(QN, len(CHECKS)) >= tau
    m = np.where(P.any(1), CHECKS[P.argmax(1)], CAP)
    out = np.full(QN, CAP); q = np.asarray(list(queries)); out[q] = m[q]
    return out

# ------------------------------------------------------------------ run everything per filter
curves, targets, imp = [], [], {}
per_query = None
S_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
TAU_GRID = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995)
C_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30)
EPS_GRID = np.round(np.arange(0, 3.01, 0.02), 2)

def pick(param_grid, budget_fn, pos, rows, target):
    """smallest-budget parameter that reaches the target HR on `rows` (else the most generous)"""
    best = None
    for p in param_grid:
        m = budget_fn(p)
        h = hr(pos, m[rows], rows)
        if h >= target and (best is None or m[rows].mean() < best[1]):
            best = (p, m[rows].mean())
    return best[0] if best else param_grid[-1]

CH = {}                                  # (filter, method, target) -> chosen budget per query
fixed_rows = []
for fname, fv in filters.items():
    tF = time.time()
    idx_raw = fv["idx"]
    NV = (idx_raw >= 0).sum(1)                # an approximate filter may return fewer than CAP candidates
    idx = np.where(idx_raw >= 0, idx_raw, 0)
    E = np.array(fv["dist"], dtype=np.float64)
    if (idx_raw < 0).any():                   # pad missing slots: far away in vector space, never checked
        last = np.array([E[q, max(NV[q] - 1, 0)] if NV[q] > 0 else 1.0 for q in range(QN)])
        E = np.where(idx_raw >= 0, E, (last * 10 + 1e-9)[:, None])
    X = np.take_along_axis(exact, idx, 1)
    X[idx_raw < 0] = 1e12
    fv["safe_idx"], fv["nv"] = idx, NV
    pos = positions(idx_raw)
    need = np.minimum(pos[:, K - 1], CAP)
    if a.ann:
        # ANN-aware target for the learned rules: an approximate filter can drop true neighbours, and no refine
        # budget can bring those back. So v5 / v6-lite learn to stop once every true neighbour THAT IS IN THE
        # LIST has been checked (for an exact filter this is the same as before, except neighbours beyond CAP).
        present = pos <= CAP
        need = np.maximum(np.where(present.any(1), np.where(present, pos, 0).max(1), K), K)
    eff = lambda m: np.minimum(np.asarray(m), NV)          # checks that really happen
    def add(method, param, m):
        curves.append({"filter": fname, "method": method, "param": param, "avg_checks": float(np.mean(eff(m))),
                       "median_checks": float(np.median(eff(m))), "HR@10": hr(pos, m), "share_perfect": perfect(pos, m)})
    add("convtraj", 0, np.full(QN, K))
    for c in C_GRID:
        if c * K <= CAP: add("fixed", c, np.full(QN, c * K))
    for mfix in range(K, CAP + 1):
        fixed_rows.append({"filter": fname, "m": mfix, "avg_checks": float(eff(np.full(QN, mfix)).mean()),
                           "HR@10": hr(pos, np.full(QN, mfix))})
    if FULL:
        for t in (1.01, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0):
            add("v1 gap", t, gap_m(E, t))
    for eps in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        add("v2 radius", eps, radius_m(E, eps))
    for cap in (20, 30, 50, 75, 100, 150, 200, 300):
        if cap <= CAP: add("oracle", cap, np.clip(need, K, cap))

    # v4 slope from the training folds' near pairs (per fold), v5 / v6 models per fold
    Fs, fnames = static_feats(E, X)
    y = np.log(np.maximum(need, K))
    R, qid, mm = round_feats(E, X, Fs)
    lab = ((need[qid] if a.ann else pos[qid, K - 1]) <= mm).astype(int)
    oof5 = np.zeros(QN); oof6 = np.zeros(len(qid)); oof6L = np.zeros(len(qid)); imp5 = np.zeros(Fs.shape[1])
    t_model = 0.0
    fold_models = {}
    for f in range(a.folds):
        tr, te = np.nonzero(FOLD != f)[0], np.nonzero(FOLD == f)[0]
        g = fit_v5(Fs, y, tr); oof5[te] = g.predict(Fs[te]); imp5 += g.feature_importances_ / a.folds
        c = fit_v6(R, lab, np.isin(qid, tr)) if FULL else None
        if FULL:
            t0 = time.time(); oof6[np.isin(qid, te)] = c.predict_proba(R[np.isin(qid, te)])[:, 1]; t_model += time.time() - t0
        cL = fit_v6L(R, lab, np.isin(qid, tr)); oof6L[np.isin(qid, te)] = cL.predict_proba1(R[np.isin(qid, te)])
        # inner 3-fold predictions inside the training folds (used only to choose s / tau for a target)
        inner5 = np.zeros(QN); inner6 = np.zeros(len(qid)); inner6L = np.zeros(len(qid))
        for j, part in enumerate(np.array_split(np.random.default_rng(f).permutation(tr), 3)):
            itr = np.setdiff1d(tr, part)
            inner5[part] = fit_v5(Fs, y, itr).predict(Fs[part])
            msk = np.isin(qid, part)
            if FULL: inner6[msk] = fit_v6(R, lab, np.isin(qid, itr)).predict_proba(R[msk])[:, 1]
            inner6L[msk] = fit_v6L(R, lab, np.isin(qid, itr)).predict_proba1(R[msk])
        slope = float(np.quantile((X[tr, :50] / np.maximum(E[tr, :50], 1e-12)).ravel(), 0.002))
        fold_models[f] = (g, c, tr, te, inner5, inner6, slope, cL, inner6L)
    if FULL:
        timing[f"{fname}_v6_model_ms_per_query"] = 1000 * t_model / QN          # batched prediction cost
        t0 = time.time()                                                          # one call per round (worst case, sklearn)
        for r_ in R[:200]: fold_models[a.folds - 1][1].predict_proba(r_[None, :])
        timing[f"{fname}_v6_single_call_ms"] = 1000 * (time.time() - t0) / 200
    t0 = time.time()
    for r_ in R[:2000]: fold_models[a.folds - 1][7].predict_proba1(r_)
    timing[f"{fname}_v6lite_single_call_ms"] = 1000 * (time.time() - t0) / 2000
    for s in S_GRID:
        add("v5 learned budget", s, np.clip(np.round(np.exp(oof5) * s), K, CAP).astype(int))
    for tau in TAU_GRID:
        if FULL: add("v6 learned stopping", tau, v6_budget(oof6, tau, range(QN)))
        add("v6-lite stopping", tau, v6_budget(oof6L, tau, range(QN)))
    for qd in ((0.002, 0.01, 0.05) if FULL else ()):          # v4 slope = qd-quantile of exact/emb, learned on the training folds
        m4 = np.zeros(QN, dtype=np.int64)
        for f in range(a.folds):
            tr, te = fold_models[f][2], fold_models[f][3]
            sl = float(np.quantile((X[tr, :50] / np.maximum(E[tr, :50], 1e-12)).ravel(), qd))
            m4[te] = bound_m(E, X, sl, te)[te]
        add("v4 bound", qd, m4)
    if fname == "brute" and FULL:
        imp["v5"] = dict(sorted(zip(fnames, imp5.round(4).tolist()), key=lambda kv: -kv[1]))
        from sklearn.inspection import permutation_importance
        g, c, tr, te = fold_models[0][:4]
        mask = np.isin(qid, te)
        pi = permutation_importance(c, R[mask], lab[mask], n_repeats=3, random_state=0, scoring="roc_auc")
        imp["v6"] = dict(sorted(zip(ROUND_NAMES + fnames, pi.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))

    # ---------------- head-to-head at target accuracy (parameters chosen on training folds only)
    for target in TARGETS:
        meths = ("fixed", "v3 radius", "v4 bound", "v5 learned budget", "v6 learned stopping", "v6-lite stopping") if FULL \
            else ("fixed", "v3 radius", "v5 learned budget", "v6-lite stopping")
        chosen = {meth: np.zeros(QN, dtype=np.int64) for meth in meths}
        params = {meth: [] for meth in chosen}
        for f in range(a.folds):
            g, c, tr, te, inner5, inner6, slope, cL, inner6L = fold_models[f]
            cbest = pick(C_GRID, lambda cc: np.full(QN, min(cc * K, CAP)), pos, tr, target)
            chosen["fixed"][te] = min(cbest * K, CAP)
            ebest = pick(EPS_GRID, lambda e: radius_m(E, e), pos, tr, target)
            chosen["v3 radius"][te] = radius_m(E, ebest)[te]
            sbest = pick(S_GRID, lambda s_: np.clip(np.round(np.exp(inner5) * s_), K, CAP).astype(int), pos, tr, target)
            chosen["v5 learned budget"][te] = np.clip(np.round(np.exp(oof5[te]) * sbest), K, CAP)
            tbest = pick(TAU_GRID, lambda t: v6_budget(inner6, t, tr), pos, tr, target) if FULL else None
            if FULL:
                chosen["v6 learned stopping"][te] = v6_budget(oof6, tbest, te)[te]
                chosen["v4 bound"][te] = bound_m(E, X, slope, te)[te]
            tLbest = pick(TAU_GRID, lambda t: v6_budget(inner6L, t, tr), pos, tr, target)
            chosen["v6-lite stopping"][te] = v6_budget(oof6L, tLbest, te)[te]
            pv = {"fixed": f"c={cbest}", "v3 radius": f"eps={ebest}", "v4 bound": f"slope={slope:.3g}", "v5 learned budget": f"s={sbest}",
                  "v6 learned stopping": f"tau={tbest}", "v6-lite stopping": f"tau={tLbest}"}
            for meth in chosen:
                params[meth].append(pv[meth])
        for meth, m in chosen.items():
            CH[(fname, meth, target)] = m
            me = eff(m)
            call = {"v6 learned stopping": timing.get(f"{fname}_v6_single_call_ms", 0.0),
                    "v6-lite stopping": timing[f"{fname}_v6lite_single_call_ms"]}.get(meth, 0.0)
            rounds = ((me - K) // STEP + 1).mean() if meth.startswith("v6") else 0
            est = fv["query_ms"] + me.mean() * timing["exact_check_us"] / 1000 \
                  + (timing.get(f"{fname}_v6_model_ms_per_query", 0) if meth == "v6 learned stopping" else rounds * call)
            est_seq = fv["query_ms"] + me.mean() * timing["exact_check_us"] / 1000 + rounds * call
            targets.append({"filter": fname, "method": meth, "target": target, "HR@10": hr(pos, m), "est_ms_one_call_per_round": est_seq,
                             "share_perfect": perfect(pos, m), "avg_checks": float(me.mean()),
                            "median_checks": float(np.median(me)), "est_ms": est, "params_per_fold": " ".join(params[meth]),
                            "hr_ceiling": timing[fname]["hr_ceiling"]})
        if fname == "brute" and FULL:
            if per_query is None:
                per_query = pd.DataFrame({"query": np.arange(QN), "fold": FOLD, "len_points": GEO[:, 0], "path_km": GEO[:, 1],
                                          "need_all10": need, "convtraj_hits": (pos <= K).sum(1),
                                          "crowd_e50_e10": Fs[:, fnames.index("crowd e50/e10")],
                                          "surprise": Fs[:, fnames.index("surprise x_kth/e10")]})
            for meth, m in chosen.items():
                per_query[f"m_{meth}@{target}"] = m
                per_query[f"hits_{meth}@{target}"] = (pos <= m[:, None]).sum(1)
    if fname == "brute" and FULL:
        P_DONE = oof6.reshape(QN, len(CHECKS))
    print(f"  {fname}: done in {time.time() - tF:.0f}s", flush=True)

# ------------------------------------------------------------------ measured end-to-end time (every filter, real exact distances)
T = pd.DataFrame(targets)
def measured_ms(fname, m):
    sidx, nv = filters[fname]["safe_idx"], filters[fname]["nv"]
    me = np.minimum(m, nv)
    t0 = time.time()
    for q in range(QN):
        cand = sidx[q, :me[q]]
        ex = np.array([fdist(q_traj[q], b_traj[j]) for j in cand])
        _ = cand[np.argsort(ex)[:K]]
    return filters[fname]["query_ms"] + 1000 * (time.time() - t0) / QN
T["measured_ms"] = np.nan
for i, rrow in T.iterrows():
    m = CH[(rrow["filter"], rrow["method"], rrow["target"])]
    over = rrow["est_ms_one_call_per_round"] - (filters[rrow["filter"]]["query_ms"] + rrow["avg_checks"] * timing["exact_check_us"] / 1000)
    T.loc[i, "measured_ms"] = measured_ms(rrow["filter"], m) + over   # + model cost when the model is called once per round
print(f"measured times done ({time.time() - T0:.0f}s)", flush=True)

# ------------------------------------------------------------------ save
pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves.csv"), index=False)
T.to_csv(os.path.join(OUT, "targets.csv"), index=False)
pd.DataFrame(fixed_rows).to_csv(os.path.join(OUT, "fixed_curve.csv"), index=False)
if per_query is not None:
    per_query.to_csv(os.path.join(OUT, "per_query.csv"), index=False)
json.dump(timing, open(os.path.join(OUT, "timing.json"), "w"), indent=2)
json.dump(imp, open(os.path.join(OUT, "importance.json"), "w"), indent=2)
if FULL: np.savez_compressed(os.path.join(OUT, "candidates_brute.npz"), idx=filters["brute"]["idx"].astype(np.int32),
                    dist=filters["brute"]["dist"].astype(np.float32), true_k=true_k.astype(np.int32),
                    exact_cand=np.take_along_axis(exact, filters["brute"]["idx"], 1).astype(np.float32),
                    p_done=P_DONE.astype(np.float32), checks=CHECKS, train_offset=TR + QN, query_offset=TR)
if os.path.exists(hn_out): os.remove(hn_out)
pd.set_option("display.width", 220)
print(T.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n{run}: all done in {time.time() - T0:.0f}s -> {OUT}")
