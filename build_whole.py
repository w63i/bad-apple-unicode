import numpy as np, math, time, faiss, common
from match import NPCA
common.init(); common.whole(True)
lib = common.lib
B = np.load('bbox.npy'); G = len(B)
place = [(1.0, 0, 0), (0.7, 0, 0), (0.7, -1, -1), (0.7, 1, -1), (0.7, -1, 1), (0.7, 1, 1)]
t = time.time()
P = np.zeros((G * 16 * len(place), 6), np.float32); D = np.zeros((len(P), 108), np.uint8)
n = 0; out = np.zeros(108, np.float32); fr = np.zeros(108, np.float32)
import ctypes
for glyph in range(G):
    for o in range(16):
        angle = (o % 8) * 2 * math.pi / 8; flip = o // 8
        for factor, off_x, off_y in place:
            params = np.array([B[glyph, 0], B[glyph, 1], 1.0, angle, flip], np.float64)
            lib.project_one(glyph, params)
            params[2] /= factor
            c, s = math.cos(angle), math.sin(angle); f = -1.0 if flip else 1.0
            ex = (B[glyph, 2] * abs(c) + B[glyph, 3] * abs(s)) / params[2]; ey = (B[glyph, 2] * abs(s) + B[glyph, 3] * abs(c)) / params[2]
            ux, uy = off_x * (0.5 - ex), off_y * (0.375 - ey)
            mx = f * ux
            params[0] = B[glyph, 0] - params[2] * (c * mx - s * uy); params[1] = B[glyph, 1] - params[2] * (s * mx + c * uy)
            lib.eval_err(glyph, params, 0, fr, 12, 9, out.ctypes.data)
            D[n] = np.clip(out * 255, 0, 255); P[n] = [glyph, *params]; n += 1
    if glyph % 1000 == 0: print(glyph, round(time.time() - t), flush=True)
np.save('wdesc_u8.npy', D); np.save('wdesc_params.npy', P)
X = D.astype(np.float32)
pca = faiss.PCAMatrix(108, NPCA); pca.train(X[::3])
q = faiss.IndexFlatL2(NPCA); idx = faiss.IndexIVFFlat(q, NPCA, 1024); Xp = pca.apply(X); idx.train(Xp[::2]); idx.add(Xp)
faiss.write_index(idx, 'wivf.index'); faiss.write_VectorTransform(pca, 'wpca.vt')
print('done', len(P), round(time.time() - t))
