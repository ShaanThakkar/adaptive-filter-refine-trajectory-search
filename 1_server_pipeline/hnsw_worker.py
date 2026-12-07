"""Runs HNSW in its own process (hnswlib can crash with 'Illegal instruction' on some nodes;
a crash here must not kill the main experiment).
   python hnsw_worker.py <emb.npy> <train_n> <query_n> <cap> <ef> <M> <threads> <out.npz>"""
import sys, time
import numpy as np
import hnswlib

emb_path, TR, QN, CAP, EF, M, TH, out = sys.argv[1], *map(int, sys.argv[2:8]), sys.argv[8]
emb = np.load(emb_path).astype(np.float32)
q, b = emb[TR:TR + QN], emb[TR + QN:]
t0 = time.time()
idx = hnswlib.Index(space="l2", dim=b.shape[1])
idx.init_index(max_elements=len(b), ef_construction=200, M=M)
idx.add_items(b, np.arange(len(b)), num_threads=TH)
build = time.time() - t0
idx.set_ef(max(EF, CAP)); idx.set_num_threads(TH)
t0 = time.time()
lab, d2 = idx.knn_query(q, k=CAP)
qtime = time.time() - t0
np.savez(out, idx=lab.astype(np.int64), dist=np.sqrt(np.maximum(d2, 0)).astype(np.float64),
         build_s=build, query_ms=1000 * qtime / QN, ef=max(EF, CAP), M=M)
print("hnsw ok", build, 1000 * qtime / QN)
