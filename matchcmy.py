import os, sys, time, numpy as np
import multiprocessing as mp
import common
from match import frame_at, KNN, NPCA
import faiss, cv2
WMIN = 110.0

LAM = float(os.environ.get('LAM', '0.3'))

def coarse_sub(frames_ink):
    D = np.load('desc_u8.npy', mmap_mode='r'); P = np.load('desc_params.npy', mmap_mode='r')
    cr = np.load('curve_ratio.npy')
    sub = np.where((cr[P[:, 0].astype(int)] >= 0.6) & (P[:, 3] >= 128))[0]
    print('index rows', len(sub), flush=True)
    rng = np.random.default_rng(0)
    pca = faiss.PCAMatrix(D.shape[1], NPCA)
    pca.train(D[np.sort(rng.choice(sub, 200000, replace=False))].astype(np.float32))
    X = np.zeros((len(sub), NPCA), np.float32)
    for i in range(0, len(sub), 400000):
        X[i:i + 400000] = pca.apply(np.ascontiguousarray(D[sub[i:i + 400000]], dtype=np.float32))
    idx = faiss.IndexFlatL2(NPCA); idx.add(X); del X
    q = np.stack([cv2.resize(f, (12, 9), interpolation=cv2.INTER_AREA) for f in frames_ink]).reshape(len(frames_ink), -1) * 255
    Q = np.concatenate([q, 255 - q]).astype(np.float32)
    _, I = idx.search(pca.apply(Q), KNN)
    I = sub[I]; n = len(frames_ink)
    return I[:n], I[n:]

def ink(glyph, params, invert, w, h):
    x = common.raw(int(glyph), np.asarray(params, np.float64).copy(), w, h)
    return np.ascontiguousarray(1 - x if invert else x, np.float32)

def joint(trio, f128, rounds, step):
    trio = [[glyph, np.asarray(params, np.float64).copy(), invert] for glyph, params, invert in trio]
    score = 9.0
    for r in range(rounds):
        for i in range(3):
            o = [trio[j] for j in range(3) if j != i]
            a, b = ink(*o[0], 128, 96), ink(*o[1], 128, 96)
            P, S = np.ascontiguousarray(a * b), np.ascontiguousarray(a + b)
            common.ctx(3, P, S, LAM)
            glyph, params, invert = trio[i]
            score = common.lib.refine(int(glyph), params, int(invert), f128, 128, 96, 120, step / (r + 1))
    return score, trio

def solve_chunk(args):
    start, end, frames, I0, I1 = args
    common.init(); common.lib.set_wmin(WMIN)
    P = np.load('desc_params.npy', mmap_mode='r')
    lib = common.lib
    out, prev = [], None
    for t in range(end - start):
        f = frames[t]
        f32, f64, f128 = frame_at(f, 32, 24), frame_at(f, 64, 48), np.ascontiguousarray(f.ravel(), np.float32)
        ids = np.concatenate([I0[t], I1[t]]); invs = np.r_[np.zeros(KNN, np.int32), np.ones(KNN, np.int32)]
        pr = P[ids]; glyph_ids = pr[:, 0].astype(np.int32); param_rows = np.ascontiguousarray(pr[:, 1:6], np.float64)
        common.ctx(0)
        errors = np.zeros(len(ids), np.float32)
        lib.eval_many(len(ids), glyph_ids, param_rows.ravel().copy(), invs, f32, 32, 24, errors)
        candidates, seen = [], set()
        for k in np.argsort(errors):
            if glyph_ids[k] in seen: continue
            seen.add(glyph_ids[k]); candidates.append((glyph_ids[k], param_rows[k].copy(), invs[k]))
            if len(candidates) >= 10: break
        common.ctx(0)
        results = sorted([(lib.refine(int(glyph), params, int(invert), f64, 64, 48, 150, 1.0), glyph, params, invert) for glyph, params, invert in candidates], key=lambda x: x[0])
        trio = [(glyph, params, invert) for _, glyph, params, invert in results[:3]]
        score, trio = joint(trio, f128, 2, 0.5)
        if prev is not None:
            e2, tri2 = joint(prev, f128, 1, 0.2)
            if e2 <= score * 1.08 + 0.001: score, trio = e2, tri2
        prev = trio
        out.append([start + t, score] + sum([[glyph, *params, invert] for glyph, params, invert in trio], []))
        if t % 300 == 0: print(f'frame {start + t} err {score:.4f}', flush=True)
    return out

def main():
    fr = np.load('frames128.npy')
    if len(sys.argv) > 1:
        ids = [int(x) for x in sys.argv[1].split(',')]; fr = fr[ids]
    inkf = (255 - fr.astype(np.float32)) / 255
    t = time.time()
    cf = 'cmy2_coarse.npz' if len(sys.argv) == 1 else None
    if cf and os.path.exists(cf):
        z = np.load(cf); I0, I1 = z['I0'], z['I1']
    else:
        I0, I1 = coarse_sub(inkf)
        if cf: np.savez(cf, I0=I0, I1=I1)
    import gc; gc.collect()
    print('coarse', round(time.time() - t), flush=True)
    n = len(inkf); workers = 2 if n > 20 else 1
    b = np.linspace(0, n, workers + 1).astype(int)
    jobs = [(b[i], b[i + 1], inkf[b[i]:b[i + 1]], I0[b[i]:b[i + 1]], I1[b[i]:b[i + 1]]) for i in range(workers)]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = sum(pool.map(solve_chunk, jobs), [])
    R = np.array(rows, np.float64)
    np.save(os.environ.get('OUT', 'solcmy2_test.npy' if len(sys.argv) > 1 else 'solcmy2.npy'), R)
    print('done', round(time.time() - t), 'mean', R[:, 1].mean())

if __name__ == '__main__':
    main()
