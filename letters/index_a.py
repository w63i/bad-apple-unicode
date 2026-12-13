import numpy as np, cv2, math, time
from numpy.lib.stride_tricks import sliding_window_view as swv

S = 256
LOFF = [0, 65536, 81920, 86016, 87040, 87296]; GSTRIDE = 87360
ROT = 16
SCALES = [(40, 400), (72, 400), (128, 400), (230, 400), (400, 400)]
DW, DH = 12, 9

def build_mips(bms):
    n = len(bms)
    mips = np.zeros((n, GSTRIDE), np.uint8)
    for glyph in range(n):
        im = bms[glyph]
        for L in range(6):
            sz = S >> L
            lv = im if L == 0 else cv2.resize(bms[glyph], (sz, sz), interpolation=cv2.INTER_AREA)
            mips[glyph, LOFF[L]:LOFF[L] + sz * sz] = lv.ravel()
    return mips

def mipimg(mips, glyph, L):
    sz = S >> L
    return mips[glyph, LOFF[L]:LOFF[L] + sz * sz].reshape(sz, sz)

def main():
    bms = np.load('bms.npy'); n = len(bms)
    t = time.time()
    mips = build_mips(bms); np.save('mips.npy', mips)
    print('mips', time.time() - t)
    rng = np.random.default_rng(1)
    descs, params = [], []
    for glyph in range(n):
        for o in range(ROT * 2):
            angle = (o % ROT) * 2 * math.pi / ROT; flip = o // ROT
            c, s = math.cos(angle), math.sin(angle); f = -1.0 if flip else 1.0
            rot = np.array([[c * f, -s], [s * f, c]])
            for crop_w, cap in SCALES:
                cell = crop_w / DW
                L = max(0, min(5, int(math.floor(math.log2(max(cell, 1))))))
                src = mipimg(mips, glyph, L).astype(np.float32)
                Nv = int(math.ceil((300 + crop_w) / cell))
                org = np.array([128.0, 128.0]) - cell * rot @ np.array([Nv / 2, Nv / 2])

                k = 1.0 / (1 << L)
                A = np.zeros((2, 3))
                A[:, :2] = cell * rot * k
                A[:, 2] = (org + cell * rot @ np.array([0.5, 0.5])) * k - 0.5
                view = cv2.warpAffine(src, A, (Nv, Nv), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                win = swv(view, (DH, DW))[::3, ::3]
                ny, nx = win.shape[:2]
                flat = win.reshape(ny * nx, DH * DW)
                mean = flat.mean(1) / 255; sd = flat.std(1) / 255
                ok = np.where((sd > 0.08))[0]
                if len(ok) == 0: continue
                if len(ok) > cap: ok = rng.choice(ok, cap, replace=False)
                y0 = (ok // nx) * 3; x0 = (ok % nx) * 3
                ctr = org[None, :] + cell * (np.stack([x0 + DW / 2, y0 + DH / 2], 1) @ rot.T)
                descs.append(flat[ok].astype(np.uint8))
                pp = np.zeros((len(ok), 6), np.float32)
                pp[:, 0] = glyph; pp[:, 1:3] = ctr; pp[:, 3] = crop_w; pp[:, 4] = angle; pp[:, 5] = flip
                params.append(pp)
        if glyph % 500 == 0: print(glyph, sum(len(d) for d in descs), round(time.time() - t))
    D = np.concatenate(descs); P = np.concatenate(params)
    np.save('desc_u8.npy', D); np.save('desc_params.npy', P)
    print('total', D.shape, round(time.time() - t))

if __name__ == '__main__':
    main()
