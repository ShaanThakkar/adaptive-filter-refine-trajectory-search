import numpy as np, pandas as pd, glob, os, sys
K=10
base=sys.argv[1]
rows=[]; rows2=[]
for R in sorted(glob.glob(f"{base}/results/final/*/")):
    run=os.path.basename(R.rstrip("/"))
    Z=np.load(R+"candidates_brute.npz"); idx,tk=Z["idx"],Z["true_k"]; CAP=idx.shape[1]
    pos=np.full((len(idx),K),CAP+1)
    for q in range(len(idx)):
        w={int(c):i+1 for i,c in enumerate(idx[q])}; pos[q]=sorted(w.get(int(t),CAP+1) for t in tk[q])
    ms=np.arange(K,CAP+1); hrf=np.array([(pos<=m).sum(1).mean()/K for m in ms])
    def fixed_for(h):
        ok=np.nonzero(hrf>=h-1e-9)[0]; return ms[ok[0]] if len(ok) else np.nan
    need=np.minimum(pos[:,K-1],CAP)
    def oracle_for(h):  # oracle with cap sweep
        for cap in range(K,CAP+1):
            m=np.clip(need,K,cap); 
            if ((pos<=m[:,None]).sum(1).mean()/K)>=h-1e-9: return m.mean()
        return np.nan
    T=pd.read_csv(R+"targets.csv"); T=T[T["filter"]=="brute"]
    for _,r in T.iterrows():
        f=fixed_for(r["HR@10"])
        rows.append(dict(run=run,target=r.target,method=r.method,HR=r["HR@10"],checks=r.avg_checks,fixed_same_HR=f,
                         saving=100*(1-r.avg_checks/f) if f==f else np.nan, ms=r.measured_ms))
    C=pd.read_csv(R+"curves.csv"); C=C[C["filter"]=="brute"]
    for h in (0.95,0.97,0.98,0.99):
        d=dict(run=run,HR=h,fixed=fixed_for(h),oracle=oracle_for(h))
        for meth in ("v2 radius","v4 bound","v5 learned budget","v6 learned stopping","v6-lite stopping"):
            c=C[C.method==meth].sort_values("avg_checks")
            ok=c[c["HR@10"]>=h]
            d[meth]=ok.avg_checks.min() if len(ok) else np.nan
        rows2.append(d)
A=pd.DataFrame(rows); B=pd.DataFrame(rows2)
pd.set_option("display.width",250); pd.set_option("display.max_rows",500)
print(A.pivot_table(index=["run","target"],columns="method",values="saving").round(1))
print(A[A.method.isin(["fixed","v3 radius","v5 learned budget","v6-lite stopping"])].pivot_table(index=["run","target"],columns="method",values="ms").round(3))
print(B.round(1).to_string())
A.to_csv(f"{base}/matched_targets.csv",index=False); B.to_csv(f"{base}/matched_curves.csv",index=False)
