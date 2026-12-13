import os, time, numpy as np, cv2, faiss
import multiprocessing as mp
import common
from match import frame_at

N = 7082
NL, FULLN = int(os.environ.get('NL', 100)), int(os.environ.get('FULLN', 14))
PFX = os.environ.get('PFX', 'solW')
COMP = [PFX + '_compA.f32', PFX + '_compB.f32']
MINGAIN = 0.25 / 12288
FULL = dict(top=2, k=10, nc=10, ev=160, npol=2, pev=120)
LIGHT = dict(top=1, k=6, nc=4, ev=70, npol=1, pev=50)
FALLBACK = dict(top=3, k=16, nc=18, ev=160, npol=3, pev=120)
SCALES0 = [1.0, 0.8]
SCALES = [1.0, 0.7, 0.45, 0.3, 0.18, 0.11]

def memmap(name, mode='r+'):
    return np.memmap(name, np.float32, mode, shape=(N, 96, 128))

def windows(h, top, scales):
    ii = cv2.integral(h.astype(np.float32))
    results = []
    for s in scales:
        hh = max(6, int(round(96 * s))); w = min(128, int(round(hh * 4 / 3)))
        st = max(2, hh // 4)
        ys = np.arange(0, 96 - hh + 1, st); xs = np.arange(0, 128 - w + 1, st)
        if len(ys) == 0: ys = np.array([0])
        if len(xs) == 0: xs = np.array([0])
        Y, X = np.meshgrid(ys, xs, indexing='ij')
        factor = ii[Y + hh, X + w] - ii[Y, X + w] - ii[Y + hh, X] + ii[Y, X]
        flat = factor.ravel(); order = np.argsort(-flat)
        picked = []
        for k in order[:top * 6]:
            y, x = Y.ravel()[k], X.ravel()[k]
            if flat[k] < 0.5: break
            if all(abs(y - py) >= hh // 2 or abs(x - px) >= w // 2 for py, px in picked):
                picked.append((y, x)); results.append((x, y, w, hh))
            if len(picked) >= top: break
    return results

def solve(args):
    j, frames, used, nofb = args
    common.init(); common.whole(True); lib = common.lib
    lib.set_flags(0, 1)
    idx = faiss.read_index('wivf.index'); pca = faiss.read_VectorTransform('wpca.vt'); idx.nprobe = 8
    WP = np.load('wdesc_params.npy')
    F = np.load('frames128.npy', mmap_mode='r')
    cin, cout = memmap(COMP[j % 2], 'r'), memmap(COMP[(j + 1) % 2])
    out, prev = [], None
    for t, frame_idx in enumerate(frames):
        f = (255 - np.asarray(F[frame_idx], np.float32)) / 255
        f64, f128 = frame_at(f, 64, 48), np.ascontiguousarray(f.ravel(), np.float32)
        bad = set(int(glyph) for glyph in used[t])
        if j:
            a = np.ascontiguousarray(cin[frame_idx], np.float32)
            base = {128: a.ravel(), 64: frame_at(a, 64, 48)}
            base_err = float(((a.ravel() - f128) ** 2).mean())
            maps = [(0, f * (1 - a), f * (1 - a) + 0.3 * f * a, 0.3 * (1 - f) * 0 + (1 - f) * 0),
                    (1, (1 - f) * a, (1 - f) * a + 0.3 * (1 - f) * (1 - a), None)]
        else:
            maps = [(0, f, f, None), (1, 1 - f, 1 - f, None)]

        def setc(w):
            if j: common.ctx(1, base[w])
            else: common.ctx(0)

        def search(S):
            cand = []
            for col, helpm, tgt, _ in maps:
                for (x, y, w, hh) in windows(helpm, S['top'], SCALES0 if j == 0 else SCALES):
                    patch = cv2.resize(tgt[y:y + hh, x:x + w], (12, 9), interpolation=cv2.INTER_AREA).ravel() * 255
                    _, I = idx.search(pca.apply(patch[None].astype(np.float32)), S['k'])
                    wx = (x + w / 2) / 128 - 0.5; wy = (y + hh / 2) / 128 - 0.375; ww = w / 128
                    for k in I[0]:
                        if k < 0: continue
                        glyph = int(WP[k, 0])
                        if glyph in bad: continue
                        cw = WP[k, 1:3].astype(np.float64); Ww, angle, flip = float(WP[k, 3]), float(WP[k, 4]), float(WP[k, 5])
                        crop_w = Ww / ww
                        c, s = np.cos(angle), np.sin(angle); fs = -1.0 if flip > 0.5 else 1.0
                        mx = fs * wx
                        C = cw - crop_w * np.array([c * mx - s * wy, s * mx + c * wy])
                        cand.append((glyph, np.array([C[0], C[1], crop_w, angle, flip]), col))
            if prev is not None and prev[0] not in bad:
                cand.append((prev[0], prev[1].copy(), prev[2]))
            if not cand: return None
            glyph_ids = np.array([c[0] for c in cand], np.int32); param_rows = np.ascontiguousarray(np.stack([c[1] for c in cand]), np.float64)
            colors = np.array([c[2] for c in cand], np.int32)
            setc(64)
            errors = np.zeros(len(cand), np.float32)
            lib.eval_many(len(cand), glyph_ids, param_rows.ravel().copy(), colors, f64, 64, 48, errors)
            seen, top = set(), []
            for k in np.argsort(errors):
                if (glyph_ids[k], colors[k]) in seen: continue
                seen.add((glyph_ids[k], colors[k])); top.append((glyph_ids[k], param_rows[k].copy(), colors[k]))
                if len(top) >= S['nc']: break
            if prev is not None and prev[0] not in bad and not any(x[0] == prev[0] for x in top):
                top.append((prev[0], prev[1].copy(), prev[2]))
            results = sorted([(lib.refine(int(glyph), params, int(c), f64, 64, 48, S['ev'], 0.6), glyph, params, c) for glyph, params, c in top], key=lambda x: x[0])
            setc(128)
            polished = sorted([(lib.refine(int(glyph), params, int(c), f128, 128, 96, S['pev'], 0.3), glyph, params, c) for _, glyph, params, c in results[:S['npol']]], key=lambda x: x[0])
            return polished[0]

        S = FULL if j < FULLN else LIGHT
        choice = search(S); flag = 0
        if j and (choice is None or choice[0] > base_err - MINGAIN) and not nofb[t]:
            ch2 = search(FALLBACK)
            if ch2 is not None and (choice is None or ch2[0] < choice[0]): choice = ch2
        if choice is None:
            flag = 2
            glyph = next(glyph for glyph in range(6564) if glyph not in bad)
            params = np.array([128.0, 128.0, 1.0, 0.0, 0.0]); lib.project_one(glyph, params); params[2] = 6000.0; lib.project_one(glyph, params)
            choice = (base_err if j else 1.0, glyph, params, 0)
        elif j and choice[0] > base_err - MINGAIN:
            flag = 1
        score, glyph, params, c = choice
        prev = (glyph, params.copy(), c)
        x = common.raw(int(glyph), params.copy(), 128, 96).reshape(96, 128)
        cout[frame_idx] = (a * (1 - x) + (0.0 if c else 1.0) * x) if j else ((1 - x) if c else x)
        out.append((frame_idx, float(score), [glyph, *params, c], flag))
    cout.flush()
    return out

def main():
    t0 = time.time()
    F = np.load('frames128.npy', mmap_mode='r')
    inkmean = 1 - F.reshape(N, -1).mean(1) / 255
    uniform = (inkmean > 0.997) | (inkmean < 0.003)
    frames = np.where(~uniform)[0]
    if os.environ.get('SUB'):
        a_, b_ = map(int, os.environ['SUB'].split(':')); frames = frames[(frames >= a_) & (frames < b_)]
    sol = np.load(PFX + '.npy') if os.path.exists(PFX + '.npy') else np.full((N, NL, 7), np.nan)
    err = np.load(PFX + '_err.npy') if os.path.exists(PFX + '_err.npy') else np.full((N, NL), np.nan)
    flags = np.load(PFX + '_flag.npy') if os.path.exists(PFX + '_flag.npy') else np.zeros((N, NL), np.int8)
    for c in COMP:
        if not os.path.exists(c): memmap(c, 'w+').flush()
    print('frames', len(frames), flush=True)
    for j in range(NL):
        if not np.isnan(sol[frames, j, 0]).any(): continue
        tj = time.time()
        b = np.linspace(0, len(frames), 3).astype(int)
        jobs = [(j, frames[b[i]:b[i + 1]], np.nan_to_num(sol[frames[b[i]:b[i + 1]], :j, 0], nan=-1).astype(int),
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
            sol[frame_idx, k] = [k * 37 % 6564, -1e5, -1e5, 50.0, 0.0, 0.0, 0.0]
        sol[frame_idx, 0, 6] = 1.0 if inkmean[frame_idx] > 0.5 else 0.0
    np.save(PFX + '.npy', sol)
    print('done', round((time.time() - t0) / 60), 'min', flush=True)

if __name__ == '__main__':
    main()
