import sys, subprocess, numpy as np, cv2, cairocffi as cairo
import render3 as R3
from render3 import lib, trace, glyph_matrix, paint_gray

R3.COLS = [2, 9, 16]
R3.ACC = [(0.0, 0.85, 0.95), (1.0, 0.15, 0.75), (1.0, 0.9, 0.1)]
INK = [(0, 255, 255), (255, 0, 255), (255, 255, 0)]
VW, VH = 1920, 1080

def mask(r, k, w, h):
    glyph, params, invert = R3.layer(r, k)
    s = cairo.ImageSurface(cairo.FORMAT_A8, w, h); c = cairo.Context(s)
    c.transform(glyph_matrix(params, w)); trace(c, lib[glyph]['ops'], lib[glyph]['m'])
    c.set_fill_rule(cairo.FILL_RULE_WINDING); c.fill(); s.flush()
    m = np.frombuffer(s.get_data(), np.uint8).reshape(h, s.get_stride())[:, :w]
    return (255 - m) if invert else m.copy()

def main():
    R = np.load(sys.argv[1]); F = np.load('frames320.npy', mmap_mode='r'); n = len(R)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH); ctx = cairo.Context(surf)
    buf = np.ndarray((VH, VW, 4), np.uint8, buffer=surf.get_data())
    def frame(i):
        r = R[i]
        surf.flush()
        mc, mm, my = (mask(r, k, 1440, 1080) for k in range(3))
        main = buf[:, :1440]
        main[..., 2] = 255 - mc; main[..., 1] = 255 - mm; main[..., 0] = 255 - my
        main[..., 3] = 255
        buf[:360, 1440:, :3] = cv2.resize(np.asarray(F[i]), (480, 360), interpolation=cv2.INTER_LINEAR)[..., None]
        for k in range(3):
            y = 360 + 240 * k
            m = mask(r, k, 320, 240).astype(np.uint16)
            cell = buf[y:y + 240, 1440:1760]
            for choice, val in ((2, INK[k][0]), (1, INK[k][1]), (0, INK[k][2])):
                cell[..., choice] = (255 - (m * (255 - val) + 127) // 255).astype(np.uint8)
        surf.mark_dirty()
        for k in range(3):
            R3.card(ctx, r, k, 1760, 360 + 240 * k, 160, 240)
        ctx.set_source_rgb(0.06, 0.06, 0.07)
        ctx.rectangle(1439, 0, 2, 1080); ctx.fill()
        for y in (360, 600, 840): ctx.rectangle(1440, y - 1, 480, 2); ctx.fill()
        ctx.rectangle(1759, 360, 2, 720); ctx.fill()
        for k in range(3): R3.name_strip(ctx, r, k, 1440, 600 + 240 * k, 480)
        surf.flush()
    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i, j in zip(range(len(R)), sys.argv[3].split(',')):
            frame(int(j) if len(R) > 1000 else i); surf.write_to_png(f'peek/cmy_still_{j}.png')
        return
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr0', '-s', f'{VW}x{VH}',
                           '-framerate', '30', '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                           '-pix_fmt', 'yuv420p', sys.argv[2]], stdin=subprocess.PIPE)
    for i in range(n):
        frame(i); ff.stdin.write(bytes(surf.get_data()))
        if i % 1000 == 0: print(i, flush=True)
    ff.stdin.close(); sys.exit(ff.wait())

if __name__ == '__main__':
    main()
