"""Summarise the ANN study (run after `experiments.py --ann` for every model).
   python ann_summary.py   ->  figures/ann/*.png, ANN_REPORT.md, ann_filters.csv, ann_targets.csv, ann_bundle.tar.gz (in PROJ)

Definitions (the same ones used everywhere in the report):
  filter recall@n   share of brute-force top-n (vector kNN) that the approximate filter returned
  HR ceiling        share of the TRUE exact top-10 that is in the filter's list at all = best HR@10 any refine rule can reach
  checks saved      1 - checks(method) / checks(fixed budget that reaches the SAME HR@10 on the same filter)
  time saved        1 - measured ms(method) / measured ms(fixed c*k tuned for the same target), real exact distances"""
import os, glob, json, tarfile
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR, PROJ

ANN = os.path.join(RESULTS_DIR, "ann"); FIG = os.path.join(PROJ, "figures", "ann"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
COL = {"fixed": "#666666", "v3 radius": "#00b894", "v5 learned budget": "#f47230", "v6-lite stopping": "#6a4ce2"}
METHODS = ["v3 radius", "v5 learned budget", "v6-lite stopping"]

def label(f):
    if f == "brute": return "exact kNN"
    if f.startswith("ivf_np"): return f"IVF np={f[6:]}"
    M, efc = f.split("_")[1][1:], f.split("_")[2][3:]
    return f"HNSW M={M}, efc={efc}"

runs = sorted(d for d in os.listdir(ANN) if os.path.exists(os.path.join(ANN, d, "targets.csv")))
print("runs:", runs)
FR, TR = [], []
for run in runs:
    R = os.path.join(ANN, run)
    tm = json.load(open(os.path.join(R, "timing.json")))
    T = pd.read_csv(os.path.join(R, "targets.csv")); FC = pd.read_csv(os.path.join(R, "fixed_curve.csv"))
    filters = list(dict.fromkeys(T["filter"]))
    for f in filters:
        v = tm[f]
        FR.append({"run": run, "filter": f, "label": label(f), "filter_ms": v["query_ms"], "build_s": v["build_s"],
                   "recall@10": v["index_recall@10"], "recall@50": v["index_recall@50"], "list_len": v["list_len_mean"],
                   "hr_ceiling": v["hr_ceiling"]})
        fc = FC[FC["filter"] == f].sort_values("m")
        for tg in sorted(T.target.unique()):
            t = T[(T["filter"] == f) & np.isclose(T.target, tg)].set_index("method")
            fx = t.loc["fixed"]
            for meth in ["fixed"] + METHODS:
                r = t.loc[meth]
                ok = fc[fc["HR@10"] >= r["HR@10"] - 1e-9]
                same = ok.avg_checks.iloc[0] if len(ok) else np.nan
                TR.append({"run": run, "filter": f, "label": label(f), "target": tg, "method": meth, "HR@10": r["HR@10"],
                           "hr_ceiling": v["hr_ceiling"], "reached": bool(r["HR@10"] >= tg - 0.005),
                           "avg_checks": r["avg_checks"], "fixed_checks_same_HR": same,
                           "checks_saved_pct": np.nan if meth == "fixed" else 100 * (1 - r["avg_checks"] / same),
                           "measured_ms": r["measured_ms"], "fixed_ms_same_target": fx["measured_ms"],
                           "time_saved_pct": np.nan if meth == "fixed" else 100 * (1 - r["measured_ms"] / fx["measured_ms"])})
FR, TR = pd.DataFrame(FR), pd.DataFrame(TR)
FR.to_csv(os.path.join(PROJ, "ann_filters.csv"), index=False); TR.to_csv(os.path.join(PROJ, "ann_targets.csv"), index=False)

# ---------- A1: what the approximate filters keep (IVF sweep + HNSW variants), per model
fig, axs = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 6.4), sharey="row", squeeze=False)
for j, run in enumerate(runs):
    d = FR[FR.run == run]; iv = d[d["filter"].str.startswith("ivf")].copy(); iv["np"] = iv["filter"].str[6:].astype(int); iv = iv.sort_values("np")
    ax = axs[0, j]
    ax.plot(iv.np, iv["recall@50"], "o-", color="#257de0", label="filter recall@50 (vs exact kNN)")
    ax.plot(iv.np, iv.hr_ceiling, "s-", color="#191919", label="HR ceiling (true top-10 in list)")
    ax.set_xscale("log", base=2); ax.set_xticks(iv.np); ax.set_xticklabels(iv.np); ax.set_ylim(0, 1.03)
    ax.set_title(run.replace("_", " "), fontsize=10); ax.set_xlabel("IVF nprobe (of 64 clusters)")
    hn = d[d["filter"].str.startswith("hnsw")]
    for _, r in hn.iterrows():
        ax.axhline(r.hr_ceiling, color="#f47230", lw=0.8, ls=":", alpha=.8)
    ax = axs[1, j]
    ax.plot(iv.np, iv.filter_ms, "o-", color="#257de0", label="IVF")
    ax.axhline(d[d["filter"] == "brute"].filter_ms.iloc[0], color="#191919", ls="--", lw=1, label="exact kNN (brute force)")
    for _, r in hn.iterrows():
        ax.axhline(r.filter_ms, color="#f47230", lw=0.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks(iv.np); ax.set_xticklabels(iv.np); ax.set_xlabel("IVF nprobe (of 64 clusters)")
axs[0, 0].set_ylabel("share"); axs[1, 0].set_ylabel("filter ms per query"); axs[0, 0].legend(fontsize=8, loc="lower right"); axs[1, 0].legend(fontsize=8)
fig.suptitle("Approximate filters: what they keep and what they cost (orange dotted = HNSW variants)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A1_filter_quality.png")); plt.close(fig)

# ---------- A2: checks saved vs fixed at the same accuracy, every filter, target 0.98
for tg in (0.98, 0.99):
    fig, axs = plt.subplots(len(runs), 1, figsize=(12, 2.6 * len(runs)), squeeze=False)
    for j, run in enumerate(runs):
        ax = axs[j, 0]; d = TR[(TR.run == run) & np.isclose(TR.target, tg)]
        order = list(dict.fromkeys(d["filter"])); x = np.arange(len(order)); w = 0.26
        for i, meth in enumerate(METHODS):
            dd = d[d.method == meth].set_index("filter").loc[order]
            vals = dd.checks_saved_pct.where(dd.reached)          # no bar when the method cannot reach the target
            ax.bar(x + (i - 1) * w, vals.fillna(0), w * .92, color=COL[meth], label=meth if j == 0 else None)
        cei = d[d.method == "fixed"].set_index("filter").loc[order].hr_ceiling
        for xi, c_ in zip(x, cei):
            if c_ < tg - 0.005:
                ax.text(xi, 0.03, f"unreachable\n(ceiling {c_:.2f})", ha="center", va="bottom", fontsize=7.5, color="#6b7780",
                        transform=ax.get_xaxis_transform())
        ax.axhline(0, color="#191919", lw=.8); ax.set_xticks(x); ax.set_xticklabels([label(f) for f in order], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("% fewer checks"); ax.set_title(run.replace("_", " "), fontsize=10, loc="left")
    axs[0, 0].legend(fontsize=8, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0))
    fig.suptitle(f"Exact checks saved vs fixed at the same HR@10, target {tg} (no bar = this filter cannot reach the target)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"A2_checks_saved_{tg}.png")); plt.close(fig)

# ---------- A3: measured time per query, fixed vs v6-lite, target 0.98
fig, axs = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 4.2), squeeze=False)
for j, run in enumerate(runs):
    ax = axs[0, j]; d = TR[(TR.run == run) & np.isclose(TR.target, 0.98)]
    order = list(dict.fromkeys(d["filter"])); y = np.arange(len(order))
    for k, meth in enumerate(["fixed", "v6-lite stopping"]):
        dd = d[d.method == meth].set_index("filter").loc[order]
        ax.barh(y + (k - .5) * .38, dd.measured_ms, .36, color=COL[meth], label=meth if j == 0 else None)
    ax.set_yticks(y); ax.set_yticklabels([label(f) for f in order], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("measured ms per query"); ax.set_title(run.replace("_", " "), fontsize=10)
axs[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Real time per query at target HR@10 = 0.98 on every filter (filter + exact checks + decisions)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A3_time_0.98.png")); plt.close(fig)

# ---------- report
L = ["# ANN study (auto-generated by ann_summary.py)\n",
     "Filter recall = share of exact-kNN (brute force) candidates returned. HR ceiling = share of the true top-10 present in the list.",
     "Checks saved = vs the fixed budget reaching the same HR@10 on the same filter. Time saved = measured, vs fixed tuned for the same target.\n",
     "## Filters\n", "| model | filter | filter ms | recall@10 | recall@50 | list length | HR ceiling |", "|---|---|---|---|---|---|---|"]
for _, r in FR.iterrows():
    L.append(f"| {r.run} | {r.label} | {r.filter_ms:.3f} | {r['recall@10']:.3f} | {r['recall@50']:.3f} | {r.list_len:.0f} | {r.hr_ceiling:.3f} |")
for tg in sorted(TR.target.unique()):
    L += [f"\n## Target HR@10 = {tg}\n", "| model | filter | method | HR@10 | reached | checks | fixed checks at same HR | checks saved | ms | time saved vs fixed |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in TR[np.isclose(TR.target, tg)].iterrows():
        cs = "" if r.method == "fixed" or pd.isna(r.checks_saved_pct) else f"{r.checks_saved_pct:+.1f}%"
        ts = "" if r.method == "fixed" else f"{r.time_saved_pct:+.1f}%"
        L.append(f"| {r.run} | {r.label} | {r.method} | {r['HR@10']:.4f} | {'yes' if r.reached else 'no'} | {r.avg_checks:.1f} | "
                 f"{r.fixed_checks_same_HR:.1f} | {cs} | {r.measured_ms:.3f} | {ts} |")
open(os.path.join(PROJ, "ANN_REPORT.md"), "w").write("\n".join(L) + "\n")

out = os.path.join(PROJ, "ann_bundle.tar.gz")
LOGS = os.environ.get("FP_LOGS", "/path/to/project/scripts/logs/trajsim")
with tarfile.open(out, "w:gz") as tf:
    for p, arc in ((os.path.join(PROJ, "ANN_REPORT.md"), "ann/ANN_REPORT.md"), (os.path.join(PROJ, "ann_filters.csv"), "ann/ann_filters.csv"),
                   (os.path.join(PROJ, "ann_targets.csv"), "ann/ann_targets.csv"), (FIG, "ann/figures"), (ANN, "ann/results")):
        tf.add(p, arcname=arc)
    for lg in glob.glob(os.path.join(LOGS, "ann_*")):
        tf.add(lg, arcname=f"ann/logs/{os.path.basename(lg)}")
print("report:", os.path.join(PROJ, "ANN_REPORT.md")); print("bundle:", out, f"{os.path.getsize(out) / 1e6:.1f} MB")
