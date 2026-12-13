import sys, time, numpy as np, cv2, faiss
from multiprocessing import Pool
import common

NPCA = 32; KNN = 300

def build_pca_index():
    D = np.load('desc_u8.npy', mmap_mode='r')
    rng = np.random.default_rng(0)
    samp = D[np.sort(rng.choice(len(D), 300000, replace=False))].astype(np.float32)
    pca = faiss.PCAMatrix(D.shape[1], NPCA); pca.train(samp)
    X = np.zeros((len(D), NPCA), np.float32)
    for i in range(0, len(D), 500000):
        X[i:i + 500000] = pca.apply(np.ascontiguousarray(D[i:i + 500000], dtype=np.float32))
    idx = faiss.IndexFlatL2(NPCA); idx.add(X)
    return pca, idx

def coarse(frames_ink):
    pca, idx = build_pca_index()
    q = np.stack([cv2.resize(f, (12, 9), interpolation=cv2.INTER_AREA) for f in frames_ink]).reshape(len(frames_ink), -1) * 255
    Q = np.concatenate([q, 255 - q]).astype(np.float32)
    _, I = idx.search(pca.apply(Q), KNN)
    n = len(frames_ink)
    return I[:n], I[n:]

def frame_at(f, w, h):
    return np.ascontiguousarray(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA).ravel(), np.float32)

def solve_chunk(args):
    start, end, frames, I0, I1 = args
    common.init()
    P = np.load('desc_params.npy', mmap_mode='r')
    out = []
    prev = None
    lib = common.lib
    for t in range(end - start):
        f = frames[t]
        f32, f64, f128 = frame_at(f, 32, 24), frame_at(f, 64, 48), np.ascontiguousarray(f.ravel(), np.float32)
        ids = np.concatenate([I0[t], I1[t]]); invs = np.r_[np.zeros(KNN, np.int32), np.ones(KNN, np.int32)]
        pr = P[ids]
        glyph_ids = pr[:, 0].astype(np.int32); param_rows = np.ascontiguousarray(pr[:, 1:6], np.float64)

        errors = np.zeros(len(ids), np.float32)
        lib.eval_many(len(ids), glyph_ids, param_rows.ravel().copy(), invs, f32, 32, 24, errors)
        order = np.argsort(errors)
        candidates, seen = [], set()
        for k in order:
            key = (glyph_ids[k], invs[k])
            if key in seen: continue
            seen.add(key); candidates.append((glyph_ids[k], param_rows[k].copy(), invs[k]))
            if len(candidates) >= 16: break
        if prev is not None: candidates.append((prev[0], prev[1].copy(), prev[2]))
        results = []
        for glyph, params, invert in candidates:
            score = lib.refine(int(glyph), params, int(invert), f64, 64, 48, 220, 1.0)
            results.append((score, glyph, params, invert))
        results.sort(key=lambda r: r[0])
        best = list(results[:3])

        polished = []
        for score, glyph, params, invert in best:
            e2 = lib.refine(int(glyph), params, int(invert), f128, 128, 96, 160, 0.3)
            polished.append((e2, glyph, params, invert))
        if prev is not None and not any(r[1] == prev[0] and r[3] == prev[2] for r in polished):
            pp = [r for r in results if r[1] == prev[0] and r[3] == prev[2]][0]
            params = pp[2].copy(); e2 = lib.refine(int(pp[1]), params, int(pp[3]), f128, 128, 96, 160, 0.3)
            polished.append((e2, pp[1], params, pp[3]))
        polished.sort(key=lambda r: r[0])
        choice = polished[0]
        if prev is not None:
            same = [r for r in polished if r[1] == prev[0] and r[3] == prev[2]]
            if same and same[0][0] <= choice[0] * 1.12 + 0.002: choice = same[0]
        score, glyph, params, invert = choice
        prev = (glyph, params.copy(), invert)
        out.append([start + t, score, glyph, *params, invert])
        if t % 200 == 0: print(f'frame {start + t} err {score:.4f}', flush=True)
    return out

def main():
    fr = np.load('frames128.npy')
    sel = slice(None)
    if len(sys.argv) > 1:
        ids = [int(x) for x in sys.argv[1].split(',')]
        fr = fr[ids]
    ink = (255 - fr.astype(np.float32)) / 255
    t = time.time()
    I0, I1 = coarse(ink); print('coarse', round(time.time() - t), flush=True)
    n = len(ink); workers = 2 if n > 20 else 1
    bounds = np.linspace(0, n, workers + 1).astype(int)
    jobs = [(bounds[i], bounds[i + 1], ink[bounds[i]:bounds[i + 1]], I0[bounds[i]:bounds[i + 1]], I1[bounds[i]:bounds[i + 1]]) for i in range(workers)]
    with Pool(workers) as pool:
        rows = sum(pool.map(solve_chunk, jobs), [])
    R = np.array(rows, np.float64)
    np.save('solution_test.npy' if len(sys.argv) > 1 else 'solution.npy', R)
    print('done', round(time.time() - t), 'mean err', R[:, 1].mean())

if __name__ == '__main__':
    main()
