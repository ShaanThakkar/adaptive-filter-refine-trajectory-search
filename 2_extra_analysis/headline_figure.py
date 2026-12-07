import pandas as pd, numpy as np, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
base, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
A = pd.read_csv(f"{base}/matched_targets.csv")
COL = {"v3 radius": "#00b894", "v5 learned budget": "#f47230", "v6 learned stopping": "#257de0", "v6-lite stopping": "#6a4ce2"}
LBL = {"v3 radius": "v3 calibrated radius (simple)", "v5 learned budget": "v5 learned budget (ours)",
       "v6 learned stopping": "v6 learned stopping, trees (ours)", "v6-lite stopping": "v6-lite stopping, logistic (ours)"}
runs = ["porto_dtw_64", "porto_dtw_256", "porto_frechet_64", "geolife_dtw_64", "geolife_frechet_64"]
fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for j, tg in enumerate((0.98, 0.99)):
    a = A[np.isclose(A.target, tg)]
    x = np.arange(len(runs)); meths = list(COL); w = 0.8 / len(meths)
    for i, m in enumerate(meths):
        s = [a[(a.run == r) & (a.method == m)].saving.iloc[0] for r in runs]
        fx = [a[(a.run == r) & (a.method == "fixed")].ms.iloc[0] for r in runs]
        t = [100 * (1 - a[(a.run == r) & (a.method == m)].ms.iloc[0] / f) for r, f in zip(runs, fx)]
        axs[0, j].bar(x + (i - 1.5) * w, s, w * .92, color=COL[m], label=LBL[m])
        axs[1, j].bar(x + (i - 1.5) * w, t, w * .92, color=COL[m])
    axs[0, j].set_title(f"target HR@10 = {tg}")
    for ax in axs[:, j]: ax.axhline(0, color="#191919", lw=.8)
    axs[1, j].set_xticks(x); axs[1, j].set_xticklabels([r.replace("_", " ") for r in runs], rotation=20, ha="right")
axs[0, 0].set_ylabel("% fewer exact checks than fixed c·k\nat the SAME accuracy")
axs[1, 0].set_ylabel("% less real time per query\nthan fixed c·k (measured)")
axs[1, 0].set_ylim(-150, 60); axs[1, 1].set_ylim(-150, 60)
axs[0, 0].legend(fontsize=8, loc="upper left")
axs[1, 1].text(0.99, 0.03, "v6 (trees) bars run below the axis:\nits sklearn model costs ~3 ms per decision", transform=axs[1, 1].transAxes,
               ha="right", fontsize=8, color="#444444")
fig.suptitle("Headline: adaptive refinement vs the standard fixed budget (brute-force filter, 1,000 queries, 5-fold CV)", fontsize=11)
fig.tight_layout(); fig.savefig(out)
