"""Runs ONE approximate filter in its own process (a crash here cannot stop the main experiment).
   python ann_worker.py <kind> <emb.npy> <train_n> <query_n> <cap> <threads> <out.npz> <params-json>
kind = hnsw  params {"M":16, "efc":200, "ef":300}   hnswlib graph; ef is raised to cap (hnswlib needs ef >= k)
kind = ivf   params {"nlist":64, "nprobe":4}         FAISS IVF-Flat; only nprobe of nlist clusters are searched
Output: idx (queries x cap, -1 = no candidate), dist (inf for -1), build_s, query_ms"""
import sys, json, time
import numpy as np

kind, emb_path = sys.argv[1], sys.argv[2]
TR, QN, CAP, TH = map(int, sys.argv[3:7])
out, P = sys.argv[7], json.loads(sys.argv[8])
emb = np.load(emb_path).astype(np.float32)
q, b = np.ascontiguousarray(emb[TR:TR + QN]), np.ascontiguousarray(emb[TR + QN:])

if kind == "hnsw":
    import hnswlib
    t0 = time.time()
    index = hnswlib.Index(space="l2", dim=b.shape[1])
    index.init_index(max_elements=len(b), ef_construction=P["efc"], M=P["M"], random_seed=0)
    index.add_items(b, np.arange(len(b)), num_threads=TH)
    build = time.time() - t0
    index.set_ef(max(P.get("ef", CAP), CAP)); index.set_num_threads(TH)
    t0 = time.time()
    try:
        lab, d2 = index.knn_query(q, k=CAP)
    except RuntimeError:                       # a weak graph may not find CAP neighbours for some queries
        lab = np.full((QN, CAP), -1, dtype=np.int64); d2 = np.full((QN, CAP), np.inf)
        for i in range(QN):
            k = CAP
            while k > 0:
                try:
                    l, d = index.knn_query(q[i:i + 1], k=k); lab[i, :k], d2[i, :k] = l[0], d[0]; break
                except RuntimeError:
                    k = int(k * 0.8)
    qtime = time.time() - t0
elif kind == "ivf":
    import faiss
    faiss.omp_set_num_threads(TH)
    t0 = time.time()
    quant = faiss.IndexFlatL2(b.shape[1])
    index = faiss.IndexIVFFlat(quant, b.shape[1], P["nlist"], faiss.METRIC_L2)
    index.cp.seed = 0
    index.train(b); index.add(b)
    build = time.time() - t0
    index.nprobe = P["nprobe"]
    t0 = time.time()
    d2, lab = index.search(q, CAP)
    qtime = time.time() - t0
    d2 = np.where(lab < 0, np.inf, d2)
else:
    raise SystemExit(f"unknown kind {kind}")

lab = np.asarray(lab, dtype=np.int64)
dist = np.where(lab < 0, np.inf, np.sqrt(np.maximum(np.asarray(d2, dtype=np.float64), 0)))
np.savez(out, idx=lab, dist=dist, build_s=build, query_ms=1000 * qtime / QN)
print(kind, P, "ok", round(build, 2), "s build", round(1000 * qtime / QN, 4), "ms/query", flush=True)
