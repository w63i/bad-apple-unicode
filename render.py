import sys, math, pickle, subprocess, numpy as np, cairocffi as cairo
from glyphs import trace

OW, OH = 960, 720
lib = pickle.load(open('lib.pkl', 'rb'))

def draw(ctx, row, label=True):
    _, err, glyph, center_x, center_y, crop_w, angle, flip, invert = row
    glyph = int(glyph); invert = int(invert); G = lib[glyph]
    fg, bg = (0, 0, 0), (1, 1, 1)
    if invert: fg, bg = bg, fg
    ctx.set_source_rgb(*bg); ctx.paint()
    f = -1.0 if flip > 0.5 else 1.0
    c, s = math.cos(angle), math.sin(angle)

    rot_inv = np.array([[f * c, f * s], [-s, c]])
    A = (OW / crop_w) * rot_inv
    t = np.array([OW * 0.5, OW * 0.375]) - A @ np.array([center_x, center_y])
    ctx.save()
    ctx.transform(cairo.Matrix(A[0, 0], A[1, 0], A[0, 1], A[1, 1], t[0], t[1]))
    trace(ctx, G['ops'], G['m'])
    ctx.restore()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
    ctx.set_source_rgb(*fg); ctx.fill()
    if label:
        choice = chr(G['cp'])
        code = f"U+{G['cp']:04X}"
        ang = (math.degrees(angle) % 360)
        info = f"{code}  {ang:.0f}°  {OW / crop_w * 0.8 * 256 / OW:.1f}×" + ("  mirrored" if flip > 0.5 else "")
        ctx.select_font_face('DejaVu Sans'); ctx.set_font_size(17)
        tw = ctx.text_extents(info)[4]
        bw, bh = 46 + tw + 18, 40
        x0, y0 = OW - bw - 16, OH - bh - 16
        r = bh / 2
        ctx.new_path()
        ctx.arc(x0 + r, y0 + r, r, math.pi / 2, 3 * math.pi / 2)
        ctx.arc(x0 + bw - r, y0 + r, r, -math.pi / 2, math.pi / 2)
        ctx.close_path()
        ctx.set_source_rgba(0.45, 0.45, 0.45, 0.72); ctx.fill()

        k = 26 / 256.0
        ctx.save(); ctx.translate(x0 + 10, y0 + 7); ctx.scale(k, k)
        trace(ctx, G['ops'], G['m']); ctx.restore()
        ctx.set_source_rgb(1, 1, 1); ctx.fill()
        ctx.move_to(x0 + 46, y0 + bh / 2 + 5.5); ctx.show_text(info)

def main():
    R = np.load(sys.argv[1])
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, OW, OH)
    ctx = cairo.Context(surf); ctx.set_antialias(cairo.ANTIALIAS_BEST)
    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            draw(ctx, R[i]); surf.write_to_png(f'peek/still_{i}.png')
        return
    out = sys.argv[2]
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr0', '-s', f'{OW}x{OH}',
                           '-framerate', '30', '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                           '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for k, row in enumerate(R):
        draw(ctx, row); surf.flush()
        ff.stdin.write(bytes(surf.get_data()))
        if k % 1000 == 0: print(k, flush=True)
    ff.stdin.close(); sys.exit(ff.wait())

if __name__ == '__main__':
    main()
