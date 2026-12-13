import os, sys, time, numpy as np, cv2, faiss
import multiprocessing as mp
import common
from match import frame_at, NPCA

NL, SEG = int(os.environ.get('NL', 24)), int(os.environ.get('SEG', 300))
OUT = os.environ.get('OUT', 'solN.npy'); ERR = OUT.replace('.npy', '_err.npy')
NMAX = int(os.environ.get('NMAX', 10**9))

def comp_img(layers, w, h):
    glyph, params, c = layers[0, 0], layers[0, 1:6], layers[0, 6]
    a = common.raw(int(glyph), params.copy(), w, h)
    if c: a = 1 - a
    for L in layers[1:]:
        b = common.raw(int(L[0]), L[1:6].copy(), w, h)
        a = a * (1 - b) + (0.0 if L[6] else 1.0) * b
    return np.ascontiguousarray(a, np.float32)

def build_index():
    D = np.load('desc_u8.npy', mmap_mode='r'); P = np.load('desc_params.npy', mmap_mode='r')
    cr = np.load('curve_ratio.npy')
    sub = np.arange(len(P)) if os.environ.get('ALLGLYPHS', '1') == '1' else np.where(cr[P[:, 0].astype(int)] >= 0.6)[0]
    rng = np.random.default_rng(0)
    pca = faiss.PCAMatrix(D.shape[1], NPCA)
    pca.train(D[np.sort(rng.choice(sub, 200000, replace=False))].astype(np.float32))
    X = np.zeros((len(sub), NPCA), np.float32)
    for i in range(0, len(sub), 400000):
        X[i:i + 400000] = pca.apply(np.ascontiguousarray(D[sub[i:i + 400000]], dtype=np.float32))
    idx = faiss.IndexFlatL2(NPCA); idx.add(X)
    Ws = P[sub, 3].copy()
    return pca, idx, sub, Ws

def solve(args):
    j, frames, IA, IB, below = args
    common.init()
    lib = common.lib
    lib.set_wmin(8.0)
    P = np.load('desc_params.npy', mmap_mode='r')
    F = np.load('frames128.npy', mmap_mode='r')
    knn = IA.shape[1]
    nc, ev, npol = (16, 220, 3) if j == 0 else (9, 160, 2)
    out, prev = [], None
    for t, frame_idx in enumerate(frames):
        f = (255 - np.asarray(F[frame_idx], np.float32)) / 255
        fr = {32: frame_at(f, 32, 24), 64: frame_at(f, 64, 48), 128: np.ascontiguousarray(f.ravel(), np.float32)}
        ids = np.concatenate([IA[t], IB[t]]); colors = np.r_[np.zeros(knn, np.int32), np.ones(knn, np.int32)]
        rows = P[ids]; glyph_ids = rows[:, 0].astype(np.int32); param_rows = np.ascontiguousarray(rows[:, 1:6], np.float64)
        if j:
            base = {w: comp_img(below[t], w, w * 3 // 4) for w in (32, 64, 128)}
            setc = lambda w: common.ctx(1, base[w])
        else:
            setc = lambda w: common.ctx(0)
        setc(32)
        errors = np.zeros(len(ids), np.float32)
        lib.eval_many(len(ids), glyph_ids, param_rows.ravel().copy(), colors, fr[32], 32, 24, errors)
        candidates, seen = [], set()
        for k in np.argsort(errors):
            if (glyph_ids[k], colors[k]) in seen: continue
            seen.add((glyph_ids[k], colors[k])); candidates.append((glyph_ids[k], param_rows[k].copy(), colors[k]))
            if len(candidates) >= nc: break
        if prev is not None: candidates.append((prev[0], prev[1].copy(), prev[2]))
        setc(64)
        results = sorted([(lib.refine(int(glyph), params, int(c), fr[64], 64, 48, ev, 1.0), glyph, params, c) for glyph, params, c in candidates], key=lambda x: x[0])
        top = results[:npol]
        if prev is not None and not any(x[1] == prev[0] and x[3] == prev[2] for x in top):
            top += [x for x in results if x[1] == prev[0] and x[3] == prev[2]][:1]
        setc(128)
        polished = sorted([(lib.refine(int(glyph), params, int(c), fr[128], 128, 96, 140, 0.3), glyph, params, c) for _, glyph, params, c in top], key=lambda x: x[0])
        ch = polished[0]
        if prev is not None:
            same = [x for x in polished if x[1] == prev[0] and x[3] == prev[2]]
            if same and same[0][0] <= ch[0] * 1.12 + 0.0015: ch = same[0]
        score, glyph, params, c = ch
        prev = (glyph, params.copy(), c)
        out.append((frame_idx, score, [glyph, *params, c]))
    return out

def main():
    N = min(NMAX, len(np.load('frames128.npy', mmap_mode='r')))
    sol = np.load(OUT) if os.path.exists(OUT) else np.full((N, NL, 7), np.nan)
    err = np.load(ERR) if os.path.exists(ERR) else np.full((N, NL), np.nan)
    t0 = time.time()
    pca, idx, sub, Ws = build_index()
    print('index', len(sub), round(time.time() - t0), flush=True)
    F = np.load('frames128.npy', mmap_mode='r')
    common.init()
    for j in range(NL):
        frames = np.arange(j * SEG, N)
        if len(frames) == 0: break
        if not np.isnan(sol[frames, j, 0]).any(): continue
        tj = time.time()
        Q = []
        for frame_idx in frames:
            f = (255 - np.asarray(F[frame_idx], np.float32)) / 255
            if j == 0:
                q = cv2.resize(f, (12, 9), interpolation=cv2.INTER_AREA); Q.append((q, 1 - q))
            else:
                a = comp_img(sol[frame_idx, :j], 128, 96).reshape(96, 128)
                tb = f * (1 - a) + 0.3 * f * a
                tw = (1 - f) * a + 0.3 * (1 - f) * (1 - a)
                Q.append((cv2.resize(tb, (12, 9), interpolation=cv2.INTER_AREA), cv2.resize(tw, (12, 9), interpolation=cv2.INTER_AREA)))
        Q = np.array(Q, np.float32).reshape(len(frames), 2, -1) * 255
        knn = 300 if j == 0 else 200
        _, IA = idx.search(pca.apply(np.ascontiguousarray(Q[:, 0])), knn)
        _, IB = idx.search(pca.apply(np.ascontiguousarray(Q[:, 1])), knn)
        IA, IB = sub[IA], sub[IB]
        b = np.linspace(0, len(frames), 3).astype(int)
        jobs = [(j, frames[b[i]:b[i + 1]], IA[b[i]:b[i + 1]], IB[b[i]:b[i + 1]], sol[frames[b[i]:b[i + 1]], :j]) for i in range(2)]
        with mp.get_context('spawn').Pool(2) as pool:
            for chunk in pool.map(solve, jobs):
                for frame_idx, score, row in chunk:
                    sol[frame_idx, j] = row; err[frame_idx, j] = score
        np.save(OUT + '.tmp.npy', sol); os.replace(OUT + '.tmp.npy', OUT)
        np.save(ERR, err)
        print(f'layer {j + 1}: {len(frames)} frames, mean err {np.nanmean(err[frames, j]):.4f}, {round(time.time() - tj)}s', flush=True)
    print('done', round(time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
