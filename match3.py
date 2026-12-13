import sys, time, numpy as np, cv2
from multiprocessing import Pool
import common
from match import build_pca_index, frame_at

KNN = 300; NC = 14

def l2_img(r, w, h):
    a = l1_img(r, w, h)
    b = common.raw(int(r[10]), r[11:16].copy(), w, h); c = 0.0 if r[16] else 1.0
    return np.ascontiguousarray(a * (1 - b) + c * b, np.float32)

def l1_img(r, w, h):
    glyph, params, invert = int(r[2]), r[3:8].copy(), int(r[8])
    return np.ascontiguousarray(np.clip(common.raw(glyph, params, w, h) if not invert else 1 - common.raw(glyph, params, w, h), 0, 1), np.float32)

def targets(ink, R1):
    common.init()
    T = []
    for f, r in zip(ink, R1):
        a = l2_img(r, 128, 96).reshape(96, 128)
        tb = f * (1 - a) + 0.3 * f * a
        tw = (1 - f) * a + 0.3 * (1 - f) * (1 - a)
        T.append((cv2.resize(tb, (12, 9), interpolation=cv2.INTER_AREA), cv2.resize(tw, (12, 9), interpolation=cv2.INTER_AREA)))
    T = np.array(T, np.float32).reshape(len(ink), 2, -1) * 255
    return T[:, 0], T[:, 1]

def solve_chunk(args):
    start, end, frames, R1, IB, IW = args
    common.init()
    P = np.load('desc_params.npy', mmap_mode='r')
    lib = common.lib
    out, prev = [], None
    for t in range(end - start):
        f = frames[t]; r1 = R1[t].copy()
        fr = {w: (frame_at(f, w, w * 3 // 4) if w != 128 else np.ascontiguousarray(f.ravel(), np.float32)) for w in (32, 64, 128)}
        base = {w: l2_img(r1, w, w * 3 // 4) for w in (32, 64, 128)}
        ids = np.concatenate([IB[t], IW[t]]); colors = np.r_[np.zeros(KNN, np.int32), np.ones(KNN, np.int32)]
        pr = P[ids]; glyph_ids = pr[:, 0].astype(np.int32); param_rows = np.ascontiguousarray(pr[:, 1:6], np.float64)
        common.ctx(1, base[32])
        errors = np.zeros(len(ids), np.float32)
        lib.eval_many(len(ids), glyph_ids, param_rows.ravel().copy(), colors, fr[32], 32, 24, errors)
        candidates, seen = [], set()
        for k in np.argsort(errors):
            if (glyph_ids[k], colors[k]) in seen: continue
            seen.add((glyph_ids[k], colors[k])); candidates.append((glyph_ids[k], param_rows[k].copy(), colors[k]))
            if len(candidates) >= NC: break
        if prev is not None: candidates.append((prev[0], prev[1].copy(), prev[2]))
        common.ctx(1, base[64])
        results = sorted([(lib.refine(int(glyph), params, int(c), fr[64], 64, 48, 220, 1.0), glyph, params, c) for glyph, params, c in candidates], key=lambda x: x[0])
        top = results[:3]
        if prev is not None and not any(x[1] == prev[0] and x[3] == prev[2] for x in top):
            top += [x for x in results if x[1] == prev[0] and x[3] == prev[2]][:1]
        common.ctx(1, base[128])
        polished = sorted([(lib.refine(int(glyph), params, int(c), fr[128], 128, 96, 160, 0.3), glyph, params, c) for _, glyph, params, c in top], key=lambda x: x[0])
        choice = polished[0]
        if prev is not None:
            same = [x for x in polished if x[1] == prev[0] and x[3] == prev[2]]
            if same and same[0][0] <= choice[0] * 1.12 + 0.002: choice = same[0]
        e2, g2, p2, c2 = choice
        prev = (g2, p2.copy(), c2)
        out.append([*r1[:17], e2, g2, *p2, c2])
        if t % 300 == 0: print(f'frame {start + t}: 2-layer {R1[t][9]:.4f} -> 3-layer {e2:.4f}', flush=True)
    return out

def main():
    fr = np.load('frames128.npy'); R1 = np.load('solution2.npy')
    if len(sys.argv) > 1:
        ids = [int(x) for x in sys.argv[1].split(',')]; fr = fr[ids]; R1 = R1[ids]
    ink = (255 - fr.astype(np.float32)) / 255
    t = time.time()
    TB, TW = targets(ink, R1)
    pca, idx = build_pca_index()
    _, IB = idx.search(pca.apply(np.ascontiguousarray(TB)), KNN)
    _, IW = idx.search(pca.apply(np.ascontiguousarray(TW)), KNN)
    del idx
    print('coarse', round(time.time() - t), flush=True)
    n = len(ink); workers = 2 if n > 20 else 1
    b = np.linspace(0, n, workers + 1).astype(int)
    jobs = [(b[i], b[i + 1], ink[b[i]:b[i + 1]], R1[b[i]:b[i + 1]], IB[b[i]:b[i + 1]], IW[b[i]:b[i + 1]]) for i in range(workers)]
    with Pool(workers) as pool:
        rows = sum(pool.map(solve_chunk, jobs), [])
    R = np.array(rows, np.float64)
    np.save('solution3_test.npy' if len(sys.argv) > 1 else 'solution3.npy', R)
    print('done', round(time.time() - t), '2-layer', R1[:, 9].mean(), '3-layer', R[:, 17].mean())

if __name__ == '__main__':
    main()
