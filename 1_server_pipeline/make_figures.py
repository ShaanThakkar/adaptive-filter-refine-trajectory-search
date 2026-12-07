"""Figures + report for the final experiments (run after experiments.py for every model).
   python make_figures.py            -> figures/ , FINAL_REPORT.md , final_bundle.tar.gz  (in PROJ)

Per model (figures/<run>/):
  F1_accuracy_vs_work.png     HR@10 vs exact checks, every rule (brute-force filter)
  F2_filters.png              same idea for brute / Ball-tree / HNSW
  F3_query_stories.png        3 real queries on the map + why each rule stopped where it did
  F4_budgets.png              how many checks each query really needs vs what v6 / fixed give
  F5_crowding.png             embedding distance profile of easy vs hard queries
  F6_clues.png                which clues the learned rules use
Across models (figures/):
  O1_savings.png              % exact checks saved vs fixed c*k at the same target accuracy
  O2_speed_accuracy.png       milliseconds per query vs accuracy, with full scan as reference"""
import os, re, json, glob, pickle, tarfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from config import PREP_DIR, RESULTS_DIR, PROJ

FINAL = os.path.join(RESULTS_DIR, "final")
FIG = os.path.join(PROJ, "figures"); os.makedirs(FIG, exist_ok=True)
K = 10
TGT = 0.98                                   # target used for the per-query pictures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
# one fixed colour per method, the same in every figure
COL = {"fixed": "#666666", "v6 learned stopping": "#257de0", "v5 learned budget": "#f47230", "v6-lite stopping": "#6a4ce2", "v3 radius": "#00b894",
       "v2 radius": "#00b894", "v4 bound": "#f2a600", "v1 gap": "#ee7fac", "oracle": "#191919", "convtraj": "#ec4647"}
LBL = {"fixed": "fixed c·k (baseline)", "v6 learned stopping": "v6 learned stopping (ours)",
       "v5 learned budget": "v5 learned budget (ours)", "v6-lite stopping": "v6-lite stopping (ours, logistic)", "v3 radius": "v3 calibrated radius", "v2 radius": "v2 radius",
       "v4 bound": "v4 learned bound", "v1 gap": "v1 gap rule", "oracle": "oracle (needs the answer)",
       "convtraj": "ConvTraj alone"}
FCOL = {"brute": "#257de0", "balltree": "#00b894", "hnsw": "#f47230"}
FLBL = {"brute": "brute force (exact kNN)", "balltree": "Ball-tree (exact kNN)", "hnsw": "HNSW (ANN)"}

def line(ax, d, meth, **kw):
    d = d[d.method == meth].sort_values("avg_checks")
    if len(d) == 0: return
    style = dict(color=COL[meth], lw=2, marker="o", ms=4, label=LBL[meth])
    if meth == "oracle": style.update(ls="--", marker=None, lw=1.6)
    style.update(kw)
    ax.plot(d.avg_checks, d["HR@10"], **style)

runs = sorted(d for d in os.listdir(FINAL) if os.path.exists(os.path.join(FINAL, d, "targets.csv")))
print("runs:", runs)
allT, allC, timings = [], [], {}
for run in runs:
    R = os.path.join(FINAL, run); O = os.path.join(FIG, run); os.makedirs(O, exist_ok=True)
    C = pd.read_csv(os.path.join(R, "curves.csv")); T = pd.read_csv(os.path.join(R, "targets.csv"))
    PQ = pd.read_csv(os.path.join(R, "per_query.csv")); tm = json.load(open(os.path.join(R, "timing.json")))
    imp = json.load(open(os.path.join(R, "importance.json"))); Z = np.load(os.path.join(R, "candidates_brute.npz"))
    C["run"] = run; T["run"] = run; allC.append(C); allT.append(T); timings[run] = tm
    ds = run.split("_")[0]

    # ---------- F1 accuracy vs work (brute filter), full view + zoom on the high-accuracy zone
    d = C[C["filter"] == "brute"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, zoom in zip(axs, (False, True)):
        for meth in ("oracle", "fixed", "v1 gap", "v2 radius", "v4 bound", "v5 learned budget", "v6 learned stopping", "v6-lite stopping"):
            line(ax, d, meth)
        base = d[d.method == "convtraj"].iloc[0]
        ax.scatter([base.avg_checks], [base["HR@10"]], s=90, color=COL["convtraj"], zorder=5, label=LBL["convtraj"])
        ax.set_xlabel("exact distance computations per query (work)"); ax.set_ylabel("HR@10 (accuracy)")
        if zoom:
            top = d["HR@10"].max(); lo = min(0.9, top - 0.08)
            fx = d[(d.method == "fixed") & (d["HR@10"] >= top - 0.002)].avg_checks
            ax.set_ylim(lo, min(1.002, top + 0.01)); ax.set_xlim(0, (fx.min() * 1.6 if len(fx) else d.avg_checks.max()))
            ax.set_title("zoom: the high-accuracy zone")
        else:
            ax.set_title(f"{run}: accuracy vs work (up-left is better)")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(O, "F1_accuracy_vs_work.png")); plt.close(fig)

    # ---------- F2 per filter
    fl = [f for f in ("brute", "balltree", "hnsw") if f in set(C["filter"])]
    fig, axs = plt.subplots(1, len(fl), figsize=(4.3 * len(fl), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, f in zip(axs, fl):
        dd = C[C["filter"] == f]
        for meth in ("oracle", "fixed", "v5 learned budget", "v6 learned stopping", "v6-lite stopping"):
            line(ax, dd, meth)
        info = tm.get(f, {})
        ax.set_title(f"{FLBL[f]}\nfilter {info.get('query_ms', np.nan):.2f} ms/query, recall@50 vs brute {info.get('index_recall@50', np.nan):.3f}", fontsize=9)
        top = dd["HR@10"].max(); ax.set_ylim(min(0.85, top - 0.1), min(1.002, top + 0.01)); ax.set_xlabel("exact checks per query")
    axs[0].set_ylabel("HR@10"); axs[0].legend(fontsize=8, loc="lower right")
    if "hnsw_error" in tm: fig.suptitle("HNSW failed on this machine: " + tm["hnsw_error"][:80], fontsize=8)
    fig.savefig(os.path.join(O, "F2_filters.png")); plt.close(fig)

    # ---------- F3 query stories
    trajs = pickle.load(open(os.path.join(PREP_DIR, ds, "traj_list"), "rb"))
    idx, ex, tk, pd6, checks = Z["idx"], Z["exact_cand"], Z["true_k"], Z["p_done"], Z["checks"]
    off_q, off_b = int(Z["query_offset"]), int(Z["train_offset"])
    m6, mf = PQ[f"m_v6 learned stopping@{TGT}"].values, PQ[f"m_fixed@{TGT}"].values
    h6, hf = PQ[f"hits_v6 learned stopping@{TGT}"].values, PQ[f"hits_fixed@{TGT}"].values
    need = PQ["need_all10"].values
    trow = T[(T["filter"] == "brute") & (T.method == "v6 learned stopping") & (np.isclose(T.target, TGT))]
    taus = [float(x.split("=")[1]) for x in str(trow.params_per_fold.iloc[0]).split()] if len(trow) else [np.nan] * 5
    stories = []
    c = np.nonzero((h6 == K) & (m6 < mf))[0]                       # v6 stopped early and still got everything
    if len(c): stories.append(("EASY query: v6 stops early, nothing lost", c[np.lexsort((np.abs(PQ.len_points.values[c] - PQ.len_points.median()), m6[c]))[0]]))
    c = np.nonzero((h6 == K) & (hf < K))[0]                        # fixed missed, v6 kept going
    if len(c): stories.append(("HARD query: fixed c·k misses, v6 keeps checking", c[np.argmax(need[c])]))
    c = np.nonzero((h6 < K) & (m6 < need))[0]                     # honest failure case
    if len(c): stories.append(("FAILURE: v6 stops too early", c[np.argmax(need[c] - m6[c])]))
    if stories:
        fig, axs = plt.subplots(len(stories), 3, figsize=(15, 4.4 * len(stories)), gridspec_kw={"width_ratios": [1.15, 1.2, 0.9]})
        axs = np.atleast_2d(axs)
        lat0 = np.mean(np.asarray(trajs[off_q])[:, 1]); sx = np.cos(np.radians(lat0))
        for (title, q), row in zip(stories, axs):
            ax = row[0]
            true_set, conv = set(tk[q].tolist()), idx[q, :K].tolist()
            rank_of = {int(j): r + 1 for r, j in enumerate(idx[q])}
            for j in conv:
                if j not in true_set:
                    t = np.asarray(trajs[off_b + j]); ax.plot(t[:, 0] * sx, t[:, 1], color=COL["convtraj"], ls="--", lw=1, alpha=.8)
            for j in tk[q]:
                t = np.asarray(trajs[off_b + j]); ax.plot(t[:, 0] * sx, t[:, 1], color="#008a17", lw=1.3, alpha=.85)
                r = rank_of.get(int(j), None)
                if r is None or r > K:
                    ax.annotate(f"#{r if r else '>cap'}", (t[-1, 0] * sx, t[-1, 1]), fontsize=8, color="#008a17", weight="bold")
            t = np.asarray(trajs[off_q + q]); ax.plot(t[:, 0] * sx, t[:, 1], color="black", lw=2.6)
            ax.plot(t[0, 0] * sx, t[0, 1], "o", color="black", ms=6); ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{title}\nquery {q}: black = query, green = true top-10,\nred dashed = wrong ConvTraj picks, #n = embedding rank of a missed neighbour", fontsize=8.5)
            ax = row[1]
            n = min(len(idx[q]), max(need[q] + 20, mf[q] + 20, m6[q] + 20, 60))
            is_true = np.isin(idx[q, :n], tk[q])
            ax.scatter(np.arange(1, n + 1)[~is_true], ex[q, :n][~is_true], s=10, color="#bbbbbb", label="other candidates")
            ax.scatter(np.arange(1, n + 1)[is_true], ex[q, :n][is_true], s=34, color="#008a17", label="true top-10", zorder=3)
            ax.axvline(K, color=COL["convtraj"], lw=1.4, label=f"ConvTraj stops at {K} ({int((np.arange(1, n+1)[is_true] <= K).sum())}/10)")
            ax.axvline(mf[q], color=COL["fixed"], lw=1.6, ls="--", label=f"fixed stops at {mf[q]} ({hf[q]}/10)")
            ax.axvline(m6[q], color=COL["v6 learned stopping"], lw=2, label=f"v6 stops at {m6[q]} ({h6[q]}/10)")
            ax.set_xlabel("position in the ConvTraj ranking"); ax.set_ylabel(f"exact {run.split('_')[1].upper()} distance")
            ax.legend(fontsize=7.5, loc="best"); ax.set_title("each dot = one candidate, checked left to right", fontsize=9)
            ax = row[2]
            tau = taus[int(PQ.fold.iloc[q])] if len(taus) > int(PQ.fold.iloc[q]) else np.nan
            ax.plot(checks, pd6[q], "o-", color=COL["v6 learned stopping"], lw=2, ms=4)
            ax.axhline(tau, color="#191919", ls=":", lw=1.2); ax.text(0.98, tau, f"τ = {tau} (stop line)", va="bottom", ha="right", fontsize=8, transform=ax.get_yaxis_transform())
            ax.axvline(need[q], color="#008a17", lw=1, ls="--"); ax.text(need[q], 0.5, " all 10 found here", fontsize=7.5, color="#008a17", rotation=90, va="center")
            ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, max(need[q], m6[q]) + 40)
            ax.set_xlabel("exact checks so far"); ax.set_ylabel("v6: P(all true top-10 already found)")
            ax.set_title("v6 decides after every 10 checks", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(O, "F3_query_stories.png")); plt.close(fig)

    # ---------- F4 budgets
    fig, ax = plt.subplots(figsize=(7.5, 4))
    top = int(np.percentile(need, 99)) + 10
    bw = 5 if top <= 120 else 10; bins = np.arange(0, top + bw, bw)
    ax.hist(np.minimum(need, top), bins=bins, color="#bbbbbb", label="checks each query really needs (oracle)")
    ax.hist(np.minimum(m6, top), bins=bins, histtype="step", lw=2.2, color=COL["v6 learned stopping"], label=f"checks v6 used (@HR {TGT})")
    ax.axvline(np.mean(mf), color=COL["fixed"], lw=2, ls="--", label=f"fixed c·k uses {int(np.mean(mf))} for every query")
    ax.set_xlabel("exact checks for one query"); ax.set_ylabel("number of queries"); ax.legend(fontsize=8)
    ax.set_title(f"{run}: one size does not fit all queries")
    fig.savefig(os.path.join(O, "F4_budgets.png")); plt.close(fig)

    # ---------- F5 crowding profile
    Ed = Z["dist"].astype(np.float64); prof = Ed[:, :100] / np.maximum(Ed[:, K - 1:K], 1e-12)
    q1, q4 = need <= np.percentile(need, 25), need >= np.percentile(need, 75)
    fig, ax = plt.subplots(figsize=(7, 4))
    for msk, col, lab in ((q1, "#257de0", "easy queries (need fewest checks, bottom 25%)"), (q4, "#f47230", "hard queries (need most checks, top 25%)")):
        med = np.median(prof[msk], 0); lo, hi = np.percentile(prof[msk], [25, 75], 0)
        ax.plot(np.arange(1, prof.shape[1] + 1), med, color=col, lw=2, label=lab)
        ax.fill_between(np.arange(1, prof.shape[1] + 1), lo, hi, color=col, alpha=.15, lw=0)
    ax.axvline(K, color="#999999", lw=1, ls=":")
    ax.set_xlabel("candidate position in the ConvTraj ranking"); ax.set_ylabel("embedding distance / distance of #10")
    ax.set_title(f"{run}: hard queries sit in a crowd (flat curve)"); ax.legend(fontsize=8)
    fig.savefig(os.path.join(O, "F5_crowding.png")); plt.close(fig)

    # ---------- F6 clues
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, col, title in ((axs[0], "v5", COL["v5 learned budget"], "v5 (decides once): impurity importance"),
                                (axs[1], "v6", COL["v6 learned stopping"], "v6 (decides in rounds): permutation importance (AUC drop)")):
        if key not in imp: continue
        it = list(imp[key].items())[:10][::-1]
        ax.barh([k for k, _ in it], [v for _, v in it], color=col, height=.6); ax.set_title(title, fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(O, "F6_clues.png")); plt.close(fig)
    print("figures for", run)

T = pd.concat(allT); C = pd.concat(allC)
T.to_csv(os.path.join(FIG, "all_targets.csv"), index=False); C.to_csv(os.path.join(FIG, "all_curves.csv"), index=False)

# ---------- O1 savings vs fixed at the same target (brute filter)
meths = ["v3 radius", "v4 bound", "v5 learned budget", "v6 learned stopping", "v6-lite stopping"]
b = T[T["filter"] == "brute"]
targets = sorted(b.target.unique())
fig, axs = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4.3), sharey=True)
axs = np.atleast_1d(axs)
for ax, tg in zip(axs, targets):
    bt = b[np.isclose(b.target, tg)]
    x = np.arange(len(runs)); w = 0.8 / len(meths)
    for i, meth in enumerate(meths):
        vals, miss = [], []
        for run in runs:
            r = bt[bt.run == run].set_index("method")
            if meth not in r.index: vals.append(np.nan); miss.append(False); continue
            vals.append(100 * (1 - r.loc[meth, "avg_checks"] / r.loc["fixed", "avg_checks"]))
            miss.append(r.loc[meth, "HR@10"] < tg - 0.005)
        bars = ax.bar(x + (i - (len(meths) - 1) / 2) * w, vals, w * 0.92, color=COL[meth], label=LBL[meth])
        for bar, ms in zip(bars, miss):
            if ms: bar.set_hatch("///"); bar.set_alpha(.45)
    ax.axhline(0, color="#191919", lw=.8); ax.set_xticks(x); ax.set_xticklabels(runs, rotation=25, ha="right", fontsize=8)
    ax.set_title(f"target HR@10 = {tg}")
axs[0].set_ylabel("% fewer exact checks than fixed c·k"); axs[0].legend(fontsize=7.5)
fig.suptitle("Savings at the same target accuracy (hatched = missed the target by > 0.005)", fontsize=10)
fig.savefig(os.path.join(FIG, "O1_savings.png")); plt.close(fig)

# ---------- O2 speed vs accuracy (estimated ms from measured per-check cost; brute filter)
fig, axs = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 4), sharey=True)
axs = np.atleast_1d(axs)
for ax, run in zip(axs, runs):
    tm = timings[run]; cc = C[(C.run == run) & (C["filter"] == "brute")]
    for meth in ("fixed", "v5 learned budget", "v6 learned stopping", "v6-lite stopping"):
        d = cc[cc.method == meth].sort_values("avg_checks")
        call = {"v6 learned stopping": tm.get("brute_v6_single_call_ms", 0), "v6-lite stopping": tm.get("brute_v6lite_single_call_ms", 0)}.get(meth, 0)
        rounds = (d.avg_checks - K) / 10 + 1 if meth.startswith("v6") else 0
        ms = tm["brute"]["query_ms"] + d.avg_checks * tm["exact_check_us"] / 1000 + rounds * call
        ax.plot(ms, d["HR@10"], "o-", color=COL[meth], lw=2, ms=4, label=LBL[meth])
    base = cc[cc.method == "convtraj"].iloc[0]
    ax.scatter([tm["brute"]["query_ms"]], [base["HR@10"]], s=80, color=COL["convtraj"], zorder=5, label=LBL["convtraj"])
    ax.scatter([tm["exact_scan_ms"]], [1.0], s=110, marker="*", color="#191919", zorder=5, label="full exact scan")
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("ms per query (log, 1 thread; v6 model called every round)"); ax.set_title(run, fontsize=9)
axs[0].set_ylabel("HR@10"); axs[0].legend(fontsize=7.5, loc="lower right")
fig.savefig(os.path.join(FIG, "O2_speed_accuracy.png")); plt.close(fig)

# ---------- report
lines = ["# Final results (auto-generated by make_figures.py)\n",
         "All numbers: 1,000 test queries, k = 10, 5-fold cross-validation over queries. "
         "`avg_checks` = exact distance computations per query. Savings are relative to fixed c·k at the same target.\n"]
for tg in targets:
    lines.append(f"\n## Target HR@10 = {tg} (brute-force filter)\n")
    lines.append("| model | method | HR@10 | perfect queries | avg checks | saving vs fixed | measured ms/query (real exact distances + model each round) | estimated ms (same, from per-check cost) | params per fold |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        r = b[(b.run == run) & np.isclose(b.target, tg)].set_index("method")
        for meth in ["fixed"] + meths:
            if meth not in r.index: continue
            x = r.loc[meth]; sv = 100 * (1 - x.avg_checks / r.loc["fixed", "avg_checks"])
            lines.append(f"| {run} | {meth} | {x['HR@10']:.4f} | {x.share_perfect:.3f} | {x.avg_checks:.1f} | "
                         f"{'' if meth == 'fixed' else f'{sv:+.1f}%'} | {x.measured_ms:.3f} | {x.est_ms_one_call_per_round:.3f} | {x.params_per_fold} |")
lines.append("\n## Filters (timing.json)\n")
lines.append("| model | filter | filter ms/query | recall@10 vs brute | recall@50 vs brute | exact check µs | full scan ms |")
lines.append("|---|---|---|---|---|---|---|")
for run in runs:
    tm = timings[run]
    for f in ("brute", "balltree", "hnsw"):
        if f in tm:
            lines.append(f"| {run} | {f} | {tm[f]['query_ms']:.3f} | {tm[f]['index_recall@10']:.4f} | {tm[f]['index_recall@50']:.4f} | "
                         f"{tm['exact_check_us']:.1f} | {tm['exact_scan_ms']:.1f} |")
    if "hnsw_error" in tm: lines.append(f"| {run} | hnsw | FAILED: {tm['hnsw_error'][:60]} | | | | |")
lines.append("\n## Other filters at the same targets\n")
lines.append("| model | filter | target | fixed checks (HR) | v5 checks (HR) | v6 checks (HR) | v6-lite checks (HR) |")
lines.append("|---|---|---|---|---|---|---|")
for run in runs:
    for f in ("balltree", "hnsw"):
        for tg in targets:
            r = T[(T.run == run) & (T["filter"] == f) & np.isclose(T.target, tg)].set_index("method")
            if len(r) == 0: continue
            lines.append(f"| {run} | {f} | {tg} | {r.loc['fixed','avg_checks']:.1f} ({r.loc['fixed','HR@10']:.4f}) | "
                         f"{r.loc['v5 learned budget','avg_checks']:.1f} ({r.loc['v5 learned budget','HR@10']:.4f}) | "
                         f"{r.loc['v6 learned stopping','avg_checks']:.1f} ({r.loc['v6 learned stopping','HR@10']:.4f}) | "
                         f"{r.loc['v6-lite stopping','avg_checks']:.1f} ({r.loc['v6-lite stopping','HR@10']:.4f}) |")
open(os.path.join(PROJ, "FINAL_REPORT.md"), "w").write("\n".join(lines) + "\n")

out = os.path.join(PROJ, "final_bundle.tar.gz")
with tarfile.open(out, "w:gz") as tf:
    tf.add(os.path.join(PROJ, "FINAL_REPORT.md"), arcname="final/FINAL_REPORT.md")
    tf.add(FIG, arcname="final/figures")
    for run in runs:
        for fn in ("curves.csv", "targets.csv", "per_query.csv", "timing.json", "importance.json"):
            tf.add(os.path.join(FINAL, run, fn), arcname=f"final/results/{run}/{fn}")
    LOGS = os.environ.get("FP_LOGS", "/path/to/project/scripts/logs/trajsim")
    for lg in glob.glob(os.path.join(LOGS, "final_*")) + glob.glob(os.path.join(LOGS, "figures_*")):
        tf.add(lg, arcname=f"final/logs/{os.path.basename(lg)}")
print("report:", os.path.join(PROJ, "FINAL_REPORT.md")); print("bundle:", out, f"{os.path.getsize(out)/1e6:.1f} MB")
