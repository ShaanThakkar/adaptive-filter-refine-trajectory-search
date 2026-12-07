"""Deep analysis of the data, the exact distances and the learned embeddings.
Goal: understand WHY simple adaptive rules fail and WHAT signal could predict how many
candidates each query really needs.

   python analyze_data.py                 # every dataset, every trained model found
   python analyze_data.py --datasets porto

Writes everything to  analysis/<dataset>/...  and packs  analysis_bundle.tar.gz  (send that to Claude).

Per dataset (raw data):
  A  trip lengths, path length (km), straightness, point spacing, spatial extent, train/query/db shift
  B  exact distances: distribution, top-k profile, gap between the 10th and 11th neighbour,
     link between DTW and trip length (DTW is a SUM, so long trips get large values)
Per trained model (emb_<run>.npy):
  C  embedding vs exact: correlation (global and per query), ratio exact/emb, by trip length
  D  per-query difficulty: ORACLE budget = smallest shortlist that contains all true top-10
     -> how much an ideal adaptive method could save over fixed c (upper bound)
  E  features that could predict that budget (query shape, embedding distances, and the exact
     distances of the first 10 refined candidates) + their rank correlation with the budget
  F  a learned budget predictor (gradient boosting, 2-fold cross-validation over the queries)
     compared with fixed c and with the oracle at equal average cost
  G  embedding space: PCA spectrum, distance concentration, hubness
"""
import os, json, glob, pickle, argparse, tarfile, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, skew
from config import PREP_DIR, PROJ

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=["porto", "geolife"])
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--cap", type=int, default=200, help="largest shortlist considered")
a = ap.parse_args()
K, CAP = a.k, a.cap
OUT_ROOT = os.path.join(PROJ, "analysis")
os.makedirs(OUT_ROOT, exist_ok=True)


# ============================================================ helpers
def km_xy(traj, lat0):
    """(lon, lat) degrees -> local x, y in km (equirectangular, fine at city scale)"""
    t = np.asarray(traj, dtype=np.float64)
    return np.c_[t[:, 0] * 111.32 * np.cos(np.radians(lat0)), t[:, 1] * 110.57]


def l2(x, y):
    d = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2.0 * x @ y.T
    return np.sqrt(np.maximum(d, 0.0))


def pct(v, ps=(1, 5, 25, 50, 75, 95, 99)):
    v = np.asarray(v, dtype=np.float64); v = v[np.isfinite(v)]
    return {f"p{p}": float(np.percentile(v, p)) for p in ps} | {"mean": float(v.mean()), "n": int(len(v))}


def savefig(path):
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def hits_curve(emb_rank, true_k, cap):
    """first_rank[q, j] = position (1-based) of the j-th true neighbour in the embedding ranking"""
    nq = len(emb_rank)
    pos = np.empty((nq, true_k.shape[1]), dtype=np.int64)
    for q in range(nq):
        inv = np.empty(emb_rank.shape[1], dtype=np.int64); inv[emb_rank[q]] = np.arange(1, emb_rank.shape[1] + 1)
        pos[q] = inv[true_k[q]]
    return np.sort(pos, axis=1)          # sorted: pos[:, j] = budget needed to catch j+1 true neighbours


def hr_at_budgets(pos_sorted, budgets):
    """HR@K when query q refines budgets[q] candidates (refine keeps every true neighbour it sees)"""
    return float(np.mean((pos_sorted <= np.asarray(budgets)[:, None]).sum(1) / pos_sorted.shape[1]))


def interp_fixed(fixed_checks, fixed_hr, x):
    return float(np.interp(x, fixed_checks, fixed_hr))


# ============================================================ per query features
def query_features(qi_list, trajs_km, E_sorted, X_first, lens):
    """features available at query time (after refining the first K candidates)"""
    rows = []
    for r, qi in enumerate(qi_list):
        t = trajs_km[qi]
        seg = np.linalg.norm(np.diff(t, axis=0), axis=1)
        path = seg.sum()
        e = E_sorted[r]
        x = X_first[r]                                   # exact distances of the first K candidates (emb order)
        xs = np.sort(x)
        rows.append({
            "len_points": lens[qi], "path_km": path, "straightness": np.linalg.norm(t[-1] - t[0]) / max(path, 1e-9),
            "bbox_km": float(np.linalg.norm(t.max(0) - t.min(0))),
            "e1": e[0], "e10": e[K - 1], "e50": e[min(49, len(e) - 1)],
            "e10_over_e1": e[K - 1] / max(e[0], 1e-12), "e50_over_e10": e[min(49, len(e) - 1)] / max(e[K - 1], 1e-12),
            "e_spread_10_50": float(np.std(e[K - 1:50]) / max(np.mean(e[K - 1:50]), 1e-12)),
            "x_min": xs[0], "x_kth": xs[-1], "x_kth_over_e10": xs[-1] / max(e[K - 1], 1e-12),
            "x_spread": float(np.std(x) / max(np.mean(x), 1e-12)),
            "x_kth_over_xmin": xs[-1] / max(xs[0], 1e-12),
            "rank_agree_first10": float(spearmanr(e[:K], x).correlation) if np.std(x) > 0 else 0.0,
        })
    return pd.DataFrame(rows)


# ============================================================ main loop
summary_all = {}
for ds in a.datasets:
    folder = os.path.join(PREP_DIR, ds)
    if not os.path.exists(os.path.join(folder, "split.json")):
        print(f"skip {ds}: not prepared"); continue
    t_start = time.time()
    out = os.path.join(OUT_ROOT, ds); os.makedirs(out, exist_ok=True)
    split = json.load(open(os.path.join(folder, "split.json")))
    TR, QN = split["train_set"], split["query_set"]
    trajs = pickle.load(open(os.path.join(folder, "traj_list"), "rb"))
    N = len(trajs)
    lat0 = float(np.mean([p[1] for t in trajs[:500] for p in t]))
    tk = [km_xy(t, lat0) for t in trajs]
    lens = np.array([len(t) for t in trajs])
    parts = {"train": slice(0, TR), "query": slice(TR, TR + QN), "db": slice(TR + QN, N)}
    S = {"dataset": ds, "n": N, "split": split}
    print(f"\n===================== {ds} ({N} trips) =====================")

    # ---------------- A. raw data
    path_km = np.array([np.linalg.norm(np.diff(t, axis=0), axis=1).sum() for t in tk])
    straight = np.array([np.linalg.norm(t[-1] - t[0]) / max(p, 1e-9) for t, p in zip(tk, path_km)])
    spacing = np.concatenate([np.linalg.norm(np.diff(t, axis=0), axis=1) for t in tk[:3000]]) * 1000
    allpts = np.concatenate([np.asarray(t) for t in trajs])
    S["A_raw"] = {
        "length_points": pct(lens), "path_km": pct(path_km), "straightness": pct(straight),
        "point_spacing_m": pct(spacing), "zero_moves_share": float(np.mean(spacing < 1.0)),
        "lon_range": [float(allpts[:, 0].min()), float(allpts[:, 0].max())],
        "lat_range": [float(allpts[:, 1].min()), float(allpts[:, 1].max())],
        "per_split_length_mean": {k: float(lens[v].mean()) for k, v in parts.items()},
        "per_split_path_km_mean": {k: float(path_km[v].mean()) for k, v in parts.items()},
    }
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, v in parts.items():
        ax[0].hist(lens[v], bins=40, alpha=.5, density=True, label=k)
        ax[1].hist(path_km[v], bins=40, alpha=.5, density=True, label=k)
    ax[0].set_title("points per trip"); ax[1].set_title("path length (km)"); ax[0].legend()
    ax[2].hist(straight, bins=40); ax[2].set_title("straightness = endpoint dist / path")
    savefig(f"{out}/A_lengths.png")
    plt.figure(figsize=(6, 6))
    plt.hist2d(allpts[:, 0], allpts[:, 1], bins=200, norm=matplotlib.colors.LogNorm(), cmap="viridis")
    plt.title(f"{ds}: point density (log)"); savefig(f"{out}/A_density_map.png")

    # ---------------- B. exact distances
    S["B_exact"] = {}
    measures = [m for m in split.get("measures", ["dtw"]) if os.path.exists(os.path.join(folder, f"{m}_test_distance_matrix_result"))]
    exact_cache = {}
    for m in measures:
        X = np.asarray(pickle.load(open(os.path.join(folder, f"{m}_test_distance_matrix_result"), "rb")), dtype=np.float64)
        exact_cache[m] = X
        Xs = np.sort(X, axis=1)
        qlen = lens[TR:TR + QN]
        info = {
            "all_pairs": pct(X[:, ::7].ravel()),
            "d1": pct(Xs[:, 0]), "d10": pct(Xs[:, K - 1]), "d50": pct(Xs[:, 49]),
            "gap_d11_over_d10": pct(Xs[:, K] / np.maximum(Xs[:, K - 1], 1e-12)),
            "contrast_median_over_d10": pct(np.median(X, 1) / np.maximum(Xs[:, K - 1], 1e-12)),
            "spearman_d10_vs_query_length": float(spearmanr(Xs[:, K - 1], qlen).correlation),
            "exact_ties_at_rank10_share": float(np.mean(np.isclose(Xs[:, K - 1], Xs[:, K]))),
        }
        S["B_exact"][m] = info
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for p_ in (10, 50, 90):
            ax[0].plot(np.arange(1, 101), np.percentile(Xs[:, :100], p_, axis=0), label=f"p{p_} query")
        ax[0].axvline(K, ls="--", c="gray"); ax[0].set_title(f"{m}: exact distance by rank"); ax[0].legend()
        ax[1].scatter(qlen, Xs[:, K - 1], s=4, alpha=.4); ax[1].set_xlabel("query points"); ax[1].set_ylabel("exact d10")
        ax[1].set_title(f"{m}: d10 vs query length (rho={info['spearman_d10_vs_query_length']:.2f})")
        ax[2].hist(Xs[:, K] / np.maximum(Xs[:, K - 1], 1e-12), bins=50); ax[2].set_title("exact gap d11/d10")
        savefig(f"{out}/B_exact_{m}.png")

    # ---------------- per model (C-G)
    S["models"] = {}
    for emb_path in sorted(glob.glob(os.path.join(folder, "emb_*.npy"))):
        run = os.path.basename(emb_path)[4:-4]
        m = run.split("_")[1]
        if m not in exact_cache:
            continue
        print(f"--- model {run}")
        R = {}
        emb = np.load(emb_path).astype(np.float64)
        qe, be = emb[TR:TR + QN], emb[TR + QN:]
        X = exact_cache[m]
        D = l2(qe, be)
        emb_rank = np.argsort(D, axis=1, kind="stable")
        true_rank = np.argsort(X, axis=1, kind="stable")
        true_k = true_rank[:, :K]
        E_sorted = np.take_along_axis(D, emb_rank[:, :CAP], 1)
        X_first = np.take_along_axis(X, emb_rank[:, :K], 1)

        # C. embedding vs exact
        rng = np.random.default_rng(0)
        qi = rng.integers(0, QN, 20000); bi = rng.integers(0, len(be), 20000)
        R["C_global_spearman"] = float(spearmanr(D[qi, bi], X[qi, bi]).correlation)
        per_q = []
        for q in range(QN):
            top = true_rank[q, :200]
            per_q.append(spearmanr(D[q, top], X[q, top]).correlation)
        per_q = np.array(per_q)
        R["C_per_query_spearman_top200"] = pct(per_q)
        ratio = X_first[:, K - 1] / np.maximum(np.take_along_axis(D, emb_rank[:, K - 1:K], 1)[:, 0], 1e-12)
        R["C_ratio_exact_over_emb_at_rank10"] = pct(ratio)
        R["C_ratio_vs_query_length_spearman"] = float(spearmanr(ratio, lens[TR:TR + QN]).correlation)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].scatter(D[qi[:5000], bi[:5000]], X[qi[:5000], bi[:5000]], s=2, alpha=.3)
        ax[0].set_xlabel("embedding distance"); ax[0].set_ylabel(f"exact {m}"); ax[0].set_title(f"random pairs (rho={R['C_global_spearman']:.2f})")
        near = true_rank[:, :50]
        ax[1].scatter(np.take_along_axis(D, near, 1).ravel()[::5], np.take_along_axis(X, near, 1).ravel()[::5], s=2, alpha=.3)
        ax[1].set_title("true top-50 pairs only (what matters)")
        ax[2].hist(per_q, bins=40); ax[2].set_title("per-query rank correlation (true top-200)")
        savefig(f"{out}/C_emb_vs_exact_{run}.png")

        # D. oracle budget per query
        full = np.take_along_axis(D, emb_rank, 1)
        pos = hits_curve(emb_rank, true_k, CAP)             # pos[:, j] budget to catch j+1 true neighbours
        need_all, need_9 = pos[:, K - 1], pos[:, K - 2]
        R["D_oracle_budget_all10"] = pct(need_all)
        R["D_oracle_budget_9of10"] = pct(need_9)
        R["D_share_queries_needing_le"] = {str(b): float(np.mean(need_all <= b)) for b in (10, 20, 30, 50, 100, 200, 500)}
        fixed_c = np.array([1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
        fixed_checks = fixed_c * K
        fixed_hr = np.array([hr_at_budgets(pos, np.full(QN, b)) for b in fixed_checks])
        R["D_fixed_curve"] = {int(b): float(h) for b, h in zip(fixed_checks, fixed_hr)}
        # oracle with a cap: each query gets exactly what it needs (never more than cap)
        orc = []
        for cap in (20, 30, 40, 50, 75, 100, 150, 200):
            bq = np.clip(need_all, K, cap)
            orc.append({"cap": cap, "avg_checks": float(bq.mean()), "HR": hr_at_budgets(pos, bq),
                        "fixed_HR_same_cost": interp_fixed(fixed_checks, fixed_hr, bq.mean())})
        R["D_oracle_curve"] = orc

        # E. features that might predict the needed budget
        F = query_features(list(range(TR, TR + QN)), tk, E_sorted, X_first, lens)
        F["need_all"] = need_all; F["need_9"] = need_9; F["base_hits10"] = (pos <= K).sum(1)
        F["per_q_spearman"] = per_q
        F.to_csv(f"{out}/E_query_features_{run}.csv", index=False)
        target = np.log(need_all)
        corr = {c: float(spearmanr(F[c], target).correlation) for c in F.columns if c not in ("need_all", "need_9", "base_hits10", "per_q_spearman")}
        R["E_spearman_with_log_budget"] = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1])))
        plt.figure(figsize=(8, 5))
        items = list(R["E_spearman_with_log_budget"].items())
        plt.barh([k for k, _ in items][::-1], [v for _, v in items][::-1]); plt.axvline(0, c="k")
        plt.title(f"{run}: rank corr. of each feature with log(needed budget)"); savefig(f"{out}/E_feature_corr_{run}.png")

        # F. learned budget predictor, 2-fold CV over the queries (each half predicts the other)
        from sklearn.ensemble import GradientBoostingRegressor
        feats = [c for c in corr]
        Xf = F[feats].values
        idx = np.random.default_rng(1).permutation(QN); halves = [idx[:QN // 2], idx[QN // 2:]]
        pred = np.empty(QN)
        imp = np.zeros(len(feats))
        for i in (0, 1):
            tr, te = halves[1 - i], halves[i]
            g = GradientBoostingRegressor(loss="quantile", alpha=0.8, n_estimators=200, max_depth=3, random_state=0)
            g.fit(Xf[tr], target[tr]); pred[te] = g.predict(Xf[te]); imp += g.feature_importances_ / 2
        R["F_pred_vs_true_spearman"] = float(spearmanr(pred, target).correlation)
        R["F_feature_importance"] = dict(sorted(zip(feats, imp.round(4).tolist()), key=lambda kv: -kv[1]))
        learned = []
        for s in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            bq = np.clip(np.round(np.exp(pred) * s), K, CAP)
            learned.append({"scale": s, "avg_checks": float(bq.mean()), "HR": hr_at_budgets(pos, bq),
                            "fixed_HR_same_cost": interp_fixed(fixed_checks, fixed_hr, bq.mean())})
        R["F_learned_curve"] = learned
        plt.figure(figsize=(7, 5))
        plt.plot(fixed_checks, fixed_hr, "o-", label="fixed c")
        plt.plot([o["avg_checks"] for o in orc], [o["HR"] for o in orc], "s--", label="oracle (upper bound)")
        plt.plot([o["avg_checks"] for o in learned], [o["HR"] for o in learned], "^-", label="learned budget (2-fold CV)")
        plt.xlabel("avg exact checks per query"); plt.ylabel(f"HR@{K}"); plt.xlim(0, CAP); plt.grid(alpha=.3); plt.legend()
        plt.title(f"{run}: how much can adaptivity gain?"); savefig(f"{out}/F_curves_{run}.png")
        plt.figure(figsize=(6, 5))
        plt.scatter(np.exp(pred), need_all, s=4, alpha=.4); plt.xscale("log"); plt.yscale("log")
        plt.xlabel("predicted budget"); plt.ylabel("needed budget (oracle)"); plt.title(f"rho={R['F_pred_vs_true_spearman']:.2f}")
        savefig(f"{out}/F_pred_vs_true_{run}.png")

        # G. embedding space
        Z = emb - emb.mean(0)
        sv = np.linalg.svd(Z[::3], compute_uv=False) ** 2
        evr = sv / sv.sum()
        R["G_pca_dims_for_90pct_var"] = int(np.searchsorted(np.cumsum(evr), 0.90) + 1)
        R["G_pca_top5_var"] = evr[:5].round(4).tolist()
        R["G_relative_contrast"] = pct((full[:, -1] - full[:, 0]) / np.maximum(full[:, 0], 1e-12))
        R["G_d50_over_d10_emb"] = pct(full[:, 49] / np.maximum(full[:, K - 1], 1e-12))
        occ = np.bincount(emb_rank[:, :K].ravel(), minlength=len(be))
        R["G_hubness_skew_k10"] = float(skew(occ))
        R["G_db_never_in_any_top10_share"] = float(np.mean(occ == 0))
        P = Z @ np.linalg.svd(Z[::3], full_matrices=False)[2][:2].T
        plt.figure(figsize=(6, 5))
        sc = plt.scatter(P[:, 0], P[:, 1], c=np.log(lens), s=2, cmap="viridis"); plt.colorbar(sc, label="log #points")
        plt.title(f"{run}: PCA of embeddings"); savefig(f"{out}/G_pca_{run}.png")

        S["models"][run] = R
        json.dump(R, open(f"{out}/model_{run}.json", "w"), indent=2)

    json.dump(S, open(f"{out}/summary.json", "w"), indent=2)
    summary_all[ds] = S
    print(f"{ds}: done in {time.time() - t_start:.0f} s -> {out}")

# ---------------- short text report + bundle
lines = []
for ds, S in summary_all.items():
    lines.append(f"# {ds}\n- trips {S['n']}, mean points {S['A_raw']['length_points']['mean']:.1f}, "
                 f"mean path {S['A_raw']['path_km']['mean']:.2f} km")
    for m, b in S["B_exact"].items():
        lines.append(f"- {m}: exact gap d11/d10 median {b['gap_d11_over_d10']['p50']:.3f}; "
                     f"rho(d10, query length) = {b['spearman_d10_vs_query_length']:.2f}")
    for run, R in S["models"].items():
        lines.append(f"## {run}\n- needed budget for all 10: median {R['D_oracle_budget_all10']['p50']:.0f}, "
                     f"p95 {R['D_oracle_budget_all10']['p95']:.0f}")
        for o in R["D_oracle_curve"]:
            lines.append(f"  - oracle cap {o['cap']}: {o['avg_checks']:.1f} checks -> HR {o['HR']:.4f} (fixed at same cost {o['fixed_HR_same_cost']:.4f})")
        for o in R["F_learned_curve"]:
            lines.append(f"  - learned x{o['scale']}: {o['avg_checks']:.1f} checks -> HR {o['HR']:.4f} (fixed {o['fixed_HR_same_cost']:.4f})")
        top3 = list(R["E_spearman_with_log_budget"].items())[:5]
        lines.append(f"- best predictors of needed budget: {top3}")
open(os.path.join(OUT_ROOT, "REPORT.md"), "w").write("\n".join(lines))
print("\n".join(lines))
bundle = os.path.join(PROJ, "analysis_bundle.tar.gz")
with tarfile.open(bundle, "w:gz") as tar:
    tar.add(OUT_ROOT, arcname="analysis")
    for p in glob.glob(os.path.join(PROJ, "results", "*.csv")) + glob.glob(os.path.join(PROJ, "results", "*.json")):
        tar.add(p, arcname=os.path.join("results", os.path.basename(p)))
print(f"\nBundle ready: {bundle}  ({os.path.getsize(bundle) / 1e6:.1f} MB)  -> download it and share it with Claude")
