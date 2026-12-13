import os, time, numpy as np, cv2, faiss
import multiprocessing as mp
import common
from match import frame_at, NPCA

NL, FULLN = int(os.environ.get('NL', 100)), int(os.environ.get('FULLN', 14))
PFX = os.environ.get('PFX', 'solH')
N = 7082
FULL = dict(knn=300, nc=12, ev=200, npol=2, pev=140)
LIGHT = dict(knn=64, nc=4, ev=80, npol=1, pev=60)
MINGAIN = 0.25 / 12288
COMP = [PFX + '_compA.f32', PFX + '_compB.f32']

def memmap(name, mode='r+'):
    return np.memmap(name, np.float32, mode, shape=(N, 96, 128))

def get_index():
    if os.path.exists('ivf.index'):
        return faiss.read_index('ivf.index'), faiss.read_VectorTransform('pca.vt')
    D = np.load('desc_u8.npy', mmap_mode='r')
    rng = np.random.default_rng(0)
    samp = D[np.sort(rng.choice(len(D), 300000, replace=False))].astype(np.float32)
    pca = faiss.PCAMatrix(D.shape[1], NPCA); pca.train(samp)
    q = faiss.IndexFlatL2(NPCA); idx = faiss.IndexIVFFlat(q, NPCA, 4096)
    idx.train(pca.apply(samp))
    for i in range(0, len(D), 500000):
        idx.add(pca.apply(np.ascontiguousarray(D[i:i + 500000], dtype=np.float32)))
    faiss.write_index(idx, 'ivf.index'); faiss.write_VectorTransform(pca, 'pca.vt')
    return idx, pca

def solve(args):
    j, frames, IA, IB, used, nofb = args
    common.init(); lib = common.lib
    lib.set_wmin(8.0); lib.set_flags(1, 1)
    P = np.load('desc_params.npy', mmap_mode='r')
    F = np.load('frames128.npy', mmap_mode='r')
    cin, cout = memmap(COMP[j % 2], 'r'), memmap(COMP[(j + 1) % 2])
    out = []
    prev = None
    for t, frame_idx in enumerate(frames):
        f = (255 - np.asarray(F[frame_idx], np.float32)) / 255
        fr = {32: frame_at(f, 32, 24), 64: frame_at(f, 64, 48), 128: np.ascontiguousarray(f.ravel(), np.float32)}
        if j:
            b128 = np.ascontiguousarray(cin[frame_idx], np.float32)
            base = {128: b128.ravel(), 64: frame_at(b128, 64, 48), 32: frame_at(b128, 32, 24)}
            base_err = float(((b128.ravel() - fr[128]) ** 2).mean())
        bad = set(int(glyph) for glyph in used[t])
        knn = IA.shape[1]
        ids = np.concatenate([IA[t], IB[t]]); colors = np.r_[np.zeros(knn, np.int32), np.ones(knn, np.int32)]
        ok = ids >= 0; ids, colors = ids[ok], colors[ok]
        rows = P[ids]; glyph_ids = rows[:, 0].astype(np.int32); param_rows = np.ascontiguousarray(rows[:, 1:6], np.float64)
        keep = np.array([glyph not in bad for glyph in glyph_ids], bool)
        glyph_ids, param_rows, colors = glyph_ids[keep], param_rows[keep], colors[keep]
        setc = (lambda w: common.ctx(1, base[w])) if j else (lambda w: common.ctx(0))
        setc(32)
        errors = np.zeros(len(glyph_ids), np.float32)
        if len(glyph_ids): lib.eval_many(len(glyph_ids), glyph_ids, param_rows.ravel().copy(), colors, fr[32], 32, 24, errors)
        order = np.argsort(errors)

        def search(S):
            candidates, seen = [], set()
            for k in order:
                if errors[k] > 1e8: break
                if (glyph_ids[k], colors[k]) in seen: continue
                seen.add((glyph_ids[k], colors[k])); candidates.append((glyph_ids[k], param_rows[k].copy(), colors[k]))
                if len(candidates) >= S['nc']: break
            pv = None
            if prev is not None and prev[0] not in bad:
                pv = (prev[0], prev[1].copy(), prev[2]); candidates.append(pv)
            if not candidates: return None
            setc(64)
            results = sorted([(lib.refine(int(glyph), params, int(c), fr[64], 64, 48, S['ev'], 1.0), glyph, params, c) for glyph, params, c in candidates], key=lambda x: x[0])
            top = [x for x in results[:S['npol']] if x[0] < 1e8]
            if pv is not None and not any(x[1] == pv[0] and x[3] == pv[2] for x in top):
                top += [x for x in results if x[1] == pv[0] and x[3] == pv[2] and x[0] < 1e8][:1]
            if not top: return None
            setc(128)
            polished = sorted([(lib.refine(int(glyph), params, int(c), fr[128], 128, 96, S['pev'], 0.3), glyph, params, c) for _, glyph, params, c in top], key=lambda x: x[0])
            ch = polished[0]
            if pv is not None:
                same = [x for x in polished if x[1] == pv[0] and x[3] == pv[2]]
                if same and same[0][0] <= ch[0] * 1.05 + 0.0005 and (not j or same[0][0] <= base_err - MINGAIN): ch = same[0]
            return ch

        S = FULL if j < FULLN else LIGHT
        ch = search(S)
        flag = 0
        if j and (ch is None or ch[0] > base_err - MINGAIN) and not nofb[t]:
            S2 = dict(FULL); S2['nc'] = 40; S2['npol'] = 3
            ch2 = search(S2)
            if ch2 is not None and (ch is None or ch2[0] < ch[0]): ch = ch2
        if ch is None:
            flag = 2
            k = next(k for k in order if True)
            ch = (errors[k], glyph_ids[k], param_rows[k].copy(), colors[k])
        elif j and ch[0] > base_err - MINGAIN:
            flag = 1
        score, glyph, params, c = ch
        prev = (glyph, params.copy(), c)
        x = common.raw(int(glyph), params.copy(), 128, 96).reshape(96, 128)
        if j: newc = b128 * (1 - x) + (0.0 if c else 1.0) * x
        else: newc = (1 - x) if c else x
        cout[frame_idx] = newc
        out.append((frame_idx, float(score), [glyph, *params, c], flag))
    cout.flush()
    return out

def main():
    t0 = time.time()
    F = np.load('frames128.npy', mmap_mode='r')
    inkmean = 1 - F.reshape(N, -1).mean(1) / 255
    uniform = (inkmean > 0.997) | (inkmean < 0.003)
    frames = np.where(~uniform)[0]
    if os.environ.get('SUB'): a_, b_ = map(int, os.environ['SUB'].split(':')); frames = frames[(frames >= a_) & (frames < b_)]
    sol = np.load(PFX + '.npy') if os.path.exists(PFX + '.npy') else np.full((N, NL, 7), np.nan)
    err = np.load(PFX + '_err.npy') if os.path.exists(PFX + '_err.npy') else np.full((N, NL), np.nan)
    flags = np.load(PFX + '_flag.npy') if os.path.exists(PFX + '_flag.npy') else np.zeros((N, NL), np.int8)
    for c in COMP:
        if not os.path.exists(c): memmap(c, 'w+').flush()
    idx, pca = get_index(); idx.nprobe = 16
    print('index ready', round(time.time() - t0), 'nonuniform', len(frames), flush=True)
    for j in range(NL):
        if not np.isnan(sol[frames, j, 0]).any(): continue
        tj = time.time()
        S = FULL if j < FULLN else LIGHT
        cin = memmap(COMP[j % 2], 'r')
        Q = np.zeros((len(frames), 2, 108), np.float32)
        for n, frame_idx in enumerate(frames):
            f = (255 - np.asarray(F[frame_idx], np.float32)) / 255
            if j == 0:
                q = cv2.resize(f, (12, 9), interpolation=cv2.INTER_AREA); Q[n, 0] = q.ravel(); Q[n, 1] = 1 - q.ravel()
            else:
                a = cin[frame_idx]
                tb = f * (1 - a) + 0.3 * f * a
                tw = (1 - f) * a + 0.3 * (1 - f) * (1 - a)
                Q[n, 0] = cv2.resize(tb, (12, 9), interpolation=cv2.INTER_AREA).ravel()
                Q[n, 1] = cv2.resize(tw, (12, 9), interpolation=cv2.INTER_AREA).ravel()
        Q *= 255
        _, IA = idx.search(pca.apply(np.ascontiguousarray(Q[:, 0])), S['knn'])
        _, IB = idx.search(pca.apply(np.ascontiguousarray(Q[:, 1])), S['knn'])
        b = np.linspace(0, len(frames), 3).astype(int)
        jobs = [(j, frames[b[i]:b[i + 1]], IA[b[i]:b[i + 1]], IB[b[i]:b[i + 1]],
                 np.nan_to_num(sol[frames[b[i]:b[i + 1]], :j, 0], nan=-1).astype(int),
                 (flags[frames[b[i]:b[i + 1]], :j] == 1).any(1) if j >= 4 else np.zeros(b[i + 1] - b[i], bool)) for i in range(2)]
        with mp.get_context('spawn').Pool(2) as pool:
            for chunk in pool.map(solve, jobs):
                for frame_idx, score, row, flip in chunk:
                    sol[frame_idx, j] = row; err[frame_idx, j] = score; flags[frame_idx, j] = flip
        for name, arr in ((PFX + '.npy', sol), (PFX + '_err.npy', err), (PFX + '_flag.npy', flags)):
            np.save(name + '.tmp.npy', arr); os.replace(name + '.tmp.npy', name)
        print(f'layer {j + 1}: err {np.nanmean(err[frames, j]):.4f}  no-gain {int((flags[frames, j] == 1).sum())}  '
              f'fallback {int((flags[frames, j] == 2).sum())}  {round(time.time() - tj)}s  total {round((time.time() - t0) / 60)}m', flush=True)

    for frame_idx in np.where(uniform)[0]:
        for k in range(NL):
            sol[frame_idx, k] = [k * 37 % 6564, -10000.0, -10000.0, 50.0, 0.0, 0.0, 0.0]
        sol[frame_idx, 0, 6] = 1.0 if inkmean[frame_idx] > 0.5 else 0.0
    np.save(PFX + '.npy', sol)
    print('done', round((time.time() - t0) / 60), 'min', flush=True)

if __name__ == '__main__':
    main()
