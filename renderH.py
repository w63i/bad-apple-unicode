import sys, colorsys, subprocess, numpy as np, cv2, cairocffi as cairo
from render2 import paint_gray
from renderN import composite
from render2 import lib, trace
import math
BBOX = np.load('bbox.npy')

def card(ctx, L, x, y, w, h, tint, k):
    glyph = int(L[0]); angle, flip, col = L[4], L[5], L[6]
    white = (col > 0.5)
    ctx.save(); ctx.rectangle(x, y, w, h)
    ctx.set_source_rgb(*((0.10, 0.10, 0.12) if white else (0.86, 0.86, 0.88))); ctx.fill_preserve(); ctx.clip()
    bx, by, hx, hy = BBOX[glyph]
    c, s = math.cos(angle), math.sin(angle); f = -1.0 if flip > 0.5 else 1.0
    ex = hx * abs(c) + hy * abs(s); ey = hx * abs(s) + hy * abs(c)
    factor = min((w - 8) / (2 * ex), (h - 12) / (2 * ey))
    rot_inv = np.array([[f * c, f * s], [-s, c]]) * factor
    t = np.array([x + w / 2, y + (h - 4) / 2]) - rot_inv @ np.array([bx, by])
    ctx.save(); ctx.transform(cairo.Matrix(rot_inv[0, 0], rot_inv[1, 0], rot_inv[0, 1], rot_inv[1, 1], t[0], t[1]))
    trace(ctx, lib[glyph]['ops'], lib[glyph]['m']); ctx.restore()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
    ctx.set_source_rgb(*((1, 1, 1) if white else (0, 0, 0))); ctx.fill()
    ctx.rectangle(x, y + h - 4, w, 4); ctx.set_source_rgb(*tint); ctx.fill()
    ctx.restore()

VW, VH, NL = 1920, 1080, 100
CW, CH = 48, 72
TINT = [colorsys.hsv_to_rgb(0.0 + 0.52 * k / (NL - 1), 0.65, 1.0) for k in range(NL)]

def main():
    S = np.load(sys.argv[1]); F = np.load('frames320.npy', mmap_mode='r'); n = len(S)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH); ctx = cairo.Context(surf)
    def frame(i):
        composite(ctx, S[i], 0, 0, 1440, 1080)
        paint_gray(ctx, cv2.resize(np.asarray(F[i]), (480, 360), interpolation=cv2.INTER_LINEAR), 1440, 0)
        for k in range(NL):
            card(ctx, S[i, k], 1440 + (k % 10) * CW, 360 + (k // 10) * CH, CW, CH, TINT[k], k)
        ctx.set_source_rgb(0.05, 0.05, 0.06)
        ctx.rectangle(1439, 0, 2, 1080); ctx.fill()
        ctx.rectangle(1440, 359, 480, 2); ctx.fill()
        for r in range(1, 10): ctx.rectangle(1440, 360 + r * CH - 1, 480, 1); ctx.fill()
        for c in range(1, 10): ctx.rectangle(1440 + c * CW, 360, 1, 720); ctx.fill()
        surf.flush()
    if sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            frame(i); surf.write_to_png(f'peek/H_{i}.png')
        return
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, n)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr0', '-s', f'{VW}x{VH}',
                           '-framerate', '30', '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                           '-pix_fmt', 'yuv420p', sys.argv[2]], stdin=subprocess.PIPE)
    for i in range(a, b):
        frame(i); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); sys.exit(ff.wait())

if __name__ == '__main__':
    main()
