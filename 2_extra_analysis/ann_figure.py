"""Report/slide figure for the ANN study: (a) HR ceiling of each filter, (b) checks saved at the same accuracy.
   python ann_figure.py <unpacked ann folder> <out.png>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
base, out = sys.argv[1], sys.argv[2]
F = pd.read_csv(f"{base}/ann_filters.csv"); T = pd.read_csv(f"{base}/ann_targets.csv")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
order = ["exact kNN", "IVF np=1", "IVF np=2", "IVF np=4", "IVF np=8", "IVF np=16", "IVF np=32", "IVF np=64",
         "HNSW M=16, efc=200", "HNSW M=8, efc=40", "HNSW M=4, efc=16", "HNSW M=2, efc=8"]
short = ["exact\nkNN", "IVF\n1", "IVF\n2", "IVF\n4", "IVF\n8", "IVF\n16", "IVF\n32", "IVF\n64", "HNSW\nM16", "HNSW\nM8", "HNSW\nM4", "HNSW\nM2"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
x = np.arange(len(order))
g = F.groupby("label").hr_ceiling.agg(["min", "median", "max"]).reindex(order)
cols = ["#191919"] + ["#257de0"] * 7 + ["#f47230"] * 4
a1.errorbar(x, g["median"], yerr=[g["median"] - g["min"], g["max"] - g["median"]], fmt="none", ecolor="#444444", capsize=3, lw=1, zorder=2)
a1.scatter(x, g["median"], s=70, c=cols, zorder=3)
a1.axhline(0.98, color="#6b7780", ls="--", lw=1); a1.text(len(order) - 0.5, 0.985, "98% target", ha="right", fontsize=9, color="#6b7780")
a1.set_ylim(0.4, 1.02); a1.set_ylabel("HR ceiling\n(true top-10 kept by the filter)")
a1.set_title("(a) What each filter keeps: approximate filters can drop true neighbours (median and range over 5 models)", fontsize=10, loc="left")
t = T[np.isclose(T.target, 0.98)]
COL = {"v3 radius": "#00b894", "v5 learned budget": "#f47230", "v6-lite stopping": "#6a4ce2"}
w = 0.26
for i, m in enumerate(COL):
    d = t[t.method == m].groupby("label").checks_saved_pct.agg(["min", "median", "max"]).reindex(order)
    a2.bar(x + (i - 1) * w, d["median"], w * .92, color=COL[m], label=m)
    a2.errorbar(x + (i - 1) * w, d["median"], yerr=[d["median"] - d["min"], d["max"] - d["median"]], fmt="none", ecolor="#444444", capsize=2, lw=.8)
a2.axhline(0, color="#191919", lw=.8); a2.set_ylabel("% fewer exact checks\nthan fixed (same HR@10)")
a2.set_xticks(x); a2.set_xticklabels(short, fontsize=9); a2.legend(fontsize=9, ncol=3, loc="upper left")
a2.set_title("(b) Checks saved at target 98%, or at the filter's best reachable accuracy when lower (median and range over 5 models)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(out)
