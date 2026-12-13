import sys, math, subprocess, unicodedata, numpy as np, cv2, cairocffi as cairo
from render2 import lib, trace, glyph_matrix, paint_gray

VW, VH = 1920, 1080
SEG, NL = 300, 24
NEW = (1.0, 0.36, 0.37)
OLD = (0.80, 0.80, 0.84)

def fill(ctx, L, x, y, w, rgb):
    glyph = int(L[0])
    ctx.save(); ctx.translate(x, y); ctx.transform(glyph_matrix(L[1:6], w))
    trace(ctx, lib[glyph]['ops'], lib[glyph]['m']); ctx.restore()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING); ctx.set_source_rgb(*rgb); ctx.fill()

def composite(ctx, layers, x, y, w, h):
    ctx.save(); ctx.rectangle(x, y, w, h); ctx.clip()
    invert = layers[0, 6]
    ctx.set_source_rgb(*((0, 0, 0) if invert else (1, 1, 1))); ctx.paint()
    fill(ctx, layers[0], x, y, w, (1, 1, 1) if invert else (0, 0, 0))
    for L in layers[1:]:
        fill(ctx, L, x, y, w, (1, 1, 1) if L[6] else (0, 0, 0))
    ctx.restore()

def card(ctx, L, x, y, w, h, box_rgb, lw):
    ctx.save(); ctx.rectangle(x, y, w, h); ctx.set_source_rgb(0.09, 0.09, 0.105); ctx.fill_preserve(); ctx.clip()
    if L is not None:
        glyph = int(L[0]); center_x, center_y, crop_w, angle, flip = L[1:6]
        factor = min(w, h) / 290.0; off_x = x + w / 2 - 128 * factor; off_y = y + h / 2 - 128 * factor
        def gpath():
            ctx.save(); ctx.translate(off_x, off_y); ctx.scale(factor, factor); trace(ctx, lib[glyph]['ops'], lib[glyph]['m']); ctx.restore()
        gpath(); ctx.set_source_rgb(0.30, 0.30, 0.33); ctx.fill()
        f = -1.0 if flip > 0.5 else 1.0; c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c * f, -s], [s * f, c]])
        box_pts = [(off_x + q[0] * factor, off_y + q[1] * factor) for q in
               [np.array([center_x, center_y]) + crop_w * rot @ np.array(uv) for uv in [(-.5, -.375), (.5, -.375), (.5, .375), (-.5, .375)]]]
        def poly():
            ctx.new_path(); ctx.move_to(*box_pts[0]); [ctx.line_to(*q) for q in box_pts[1:]]; ctx.close_path()
        poly(); ctx.save(); ctx.clip(); gpath(); ctx.set_source_rgb(0.93, 0.93, 0.95); ctx.fill(); ctx.restore()
        poly(); ctx.set_source_rgb(*box_rgb); ctx.set_line_width(lw); ctx.stroke()
        ctx.move_to(*box_pts[0]); ctx.line_to(*box_pts[1]); ctx.set_line_width(lw * 2.2); ctx.stroke()
    ctx.restore()

def uname(cp):
    try: return unicodedata.name(chr(cp))
    except ValueError: return 'UNNAMED'

def strip(ctx, k, L, x, y, w):
    h = 28; cp = lib[int(L[0])]['cp']
    ctx.rectangle(x, y - h, w, h); ctx.set_source_rgba(0, 0, 0, 0.66); ctx.fill()
    face = lambda b: ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if b else cairo.FONT_WEIGHT_NORMAL)
    head = f"LAYER {k}   U+{cp:04X}   "
    face(True); ctx.set_font_size(13); hw = ctx.text_extents(head)[4]
    name = uname(cp); face(False); size = 13.0; ctx.set_font_size(size)
    workers = ctx.text_extents(name)[4]; avail = w - 20 - hw
    if workers > avail: size = max(8.0, size * avail / workers)
    face(True); ctx.set_font_size(13); ctx.set_source_rgb(*NEW); ctx.move_to(x + 10, y - 9.5); ctx.show_text(head)
    face(False); ctx.set_font_size(size); ctx.set_source_rgb(0.96, 0.96, 0.97); ctx.move_to(x + 10 + hw, y - 9.5); ctx.show_text(name)

def main():
    S = np.load(sys.argv[1]); F = np.load('frames320.npy', mmap_mode='r'); n = len(S)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH); ctx = cairo.Context(surf)
    CW, CH = 120, 120
    def frame(i):
        k = min(NL, i // SEG + 1)
        layers = S[i, :k]
        composite(ctx, layers, 0, 0, 1440, 1080)
        paint_gray(ctx, cv2.resize(np.asarray(F[i]), (480, 360), interpolation=cv2.INTER_LINEAR), 1440, 0)
        for j in range(NL):
            x = 1440 + (j % 4) * CW; y = 360 + (j // 4) * CH
            if j < k: card(ctx, S[i, j], x, y, CW, CH, NEW if j == k - 1 else OLD, 2.0 if j == k - 1 else 1.2)
            else: card(ctx, None, x, y, CW, CH, OLD, 1)
        ctx.set_source_rgb(0.05, 0.05, 0.06)
        ctx.rectangle(1439, 0, 2, 1080); ctx.fill()
        for r in range(7): ctx.rectangle(1440, 360 + r * CH - 1, 480, 2); ctx.fill()
        for c in range(1, 4): ctx.rectangle(1440 + c * CW - 1, 360, 2, 720); ctx.fill()
        strip(ctx, k, S[i, k - 1], 1440, 360, 480)
        surf.flush()
    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            frame(i); surf.write_to_png(f'peek/N_{i}.png')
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
