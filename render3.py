import sys, math, subprocess, numpy as np, cv2, cairocffi as cairo
import render2 as R2, unicodedata
from render2 import lib, trace, glyph_matrix, paint_gray

VW, VH = 1920, 1080
ACC = [(1.0, 0.36, 0.37), (0.30, 0.79, 0.94), (1.0, 0.78, 0.25)]
COLS = [2, 10, 18]

def layer(r, k):
    c = COLS[k]; return int(r[c]), r[c + 1:c + 6], int(r[c + 6])

def fill(ctx, glyph, params, x, y, w, rgb):
    ctx.save(); ctx.translate(x, y); ctx.transform(glyph_matrix(params, w))
    trace(ctx, lib[glyph]['ops'], lib[glyph]['m']); ctx.restore()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING); ctx.set_source_rgb(*rgb); ctx.fill()

def composite(ctx, r, x, y, w, h, ks=(0, 1, 2), bg=None):
    ctx.save(); ctx.rectangle(x, y, w, h); ctx.clip()
    if 0 in ks:
        glyph, params, invert = layer(r, 0)
        ctx.set_source_rgb(*((0, 0, 0) if invert else (1, 1, 1))); ctx.paint()
        fill(ctx, glyph, params, x, y, w, (1, 1, 1) if invert else (0, 0, 0))
    else:
        ctx.set_source_rgb(*bg); ctx.paint()
    for k in (1, 2):
        if k in ks:
            glyph, params, col = layer(r, k); fill(ctx, glyph, params, x, y, w, (1, 1, 1) if col else (0, 0, 0))
    ctx.restore()

def card(ctx, r, k, x, y, w, h):
    glyph, params, _ = layer(r, k)
    center_x, center_y, crop_w, angle, flip = params
    ctx.save(); ctx.rectangle(x, y, w, h); ctx.set_source_rgb(0.09, 0.09, 0.105); ctx.fill_preserve(); ctx.clip()
    factor = min(w, h) / 300.0; off_x = x + w / 2 - 128 * factor; off_y = y + h / 2 - 128 * factor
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
    poly(); ctx.set_source_rgb(*ACC[k]); ctx.set_line_width(2); ctx.stroke()
    ctx.move_to(*box_pts[0]); ctx.line_to(*box_pts[1]); ctx.set_line_width(4.5); ctx.stroke()
    ctx.restore()

def uname(cp):
    try: return unicodedata.name(chr(cp))
    except ValueError: return 'UNNAMED'

def name_strip(ctx, r, k, x, y, w):
    glyph = layer(r, k)[0]; cp = lib[glyph]['cp']
    code, name = f"U+{cp:04X}", uname(cp)
    h = 26
    ctx.rectangle(x, y - h, w, h); ctx.set_source_rgba(0, 0, 0, 0.62); ctx.fill()
    ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    size = 13.0; ctx.set_font_size(size)
    cw = ctx.text_extents(code + '  ')[4]
    ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    avail = w - 20 - cw
    workers = ctx.text_extents(name)[4]
    if workers > avail: size = max(8.0, size * avail / workers)
    ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(13)
    ctx.set_source_rgb(*ACC[k]); ctx.move_to(x + 10, y - 8.5); ctx.show_text(code)
    ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(size)
    ctx.set_source_rgb(0.96, 0.96, 0.97); ctx.move_to(x + 10 + cw, y - 8.5); ctx.show_text(name)

def main():
    R = np.load(sys.argv[1]); F = np.load('frames320.npy', mmap_mode='r'); n = len(R)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH); ctx = cairo.Context(surf)
    def frame(i):
        r = R[i]
        composite(ctx, r, 0, 0, 1440, 1080)
        paint_gray(ctx, cv2.resize(np.asarray(F[i]), (480, 360), interpolation=cv2.INTER_LINEAR), 1440, 0)
        for k in range(3):
            y = 360 + 240 * k
            composite(ctx, r, 1440, y, 320, 240, ks=(k,), bg=(0.33, 0.33, 0.36))
            card(ctx, r, k, 1760, y, 160, 240)

        ctx.set_source_rgb(0.06, 0.06, 0.07)
        ctx.rectangle(1439, 0, 2, 1080); ctx.fill()
        for y in (360, 600, 840): ctx.rectangle(1440, y - 1, 480, 2); ctx.fill()
        ctx.rectangle(1759, 360, 2, 720); ctx.fill()
        for k in range(3): name_strip(ctx, r, k, 1440, 360 + 240 * k + 240, 480)
        surf.flush()
    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            frame(i); surf.write_to_png(f'peek/l3_{i}.png')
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
