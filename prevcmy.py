import sys, numpy as np, cv2, common
common.init()
R = np.load(sys.argv[1]); ids = [int(x) for x in sys.argv[2].split(',')]; fr = np.load('frames128.npy')
rows = []
for r, i in zip(R, ids):
    choice = []
    for k in range(3):
        c = 2 + 7 * k; x = common.raw(int(r[c]), r[c+1:c+6].copy(), 256, 192).reshape(192, 256)
        choice.append(1 - x if r[c+6] else x)
    rgb = np.stack([1 - choice[2], 1 - choice[1], 1 - choice[0]], -1)
    rows.append(np.hstack([cv2.cvtColor(cv2.resize(fr[i], (256, 192)), cv2.COLOR_GRAY2BGR), (rgb * 255).astype(np.uint8)]))
cv2.imwrite(sys.argv[3], np.vstack(rows))
