import sys, math, pickle, subprocess, numpy as np, cv2, cairocffi as cairo
from glyphs import trace

VW, VH = 1920, 1080
lib = pickle.load(open('lib.pkl', 'rb'))
BG = (0.055, 0.055, 0.063)
TXT = (0.62, 0.62, 0.66)
HI = (0.93, 0.93, 0.95)
ACC = [(1.0, 0.36, 0.37), (0.30, 0.79, 0.94)]
MAIN = (40, 70, 1280, 960)
RX = 1370; TW_, TH_ = 245, 184

def layer(r, k):
    if k == 0: return int(r[2]), r[3:8], int(r[8])
    return int(r[10]), r[11:16], int(r[16])

def glyph_matrix(params, w):
    center_x, center_y, crop_w, angle, flip = params
    f = -1.0 if flip > 0.5 else 1.0
    c, s = math.cos(angle), math.sin(angle)
    rot_inv = np.array([[f * c, f * s], [-s, c]])
    A = (w / crop_w) * rot_inv
    t = np.array([w * 0.5, w * 0.375]) - A @ np.array([center_x, center_y])
    return cairo.Matrix(A[0, 0], A[1, 0], A[0, 1], A[1, 1], t[0], t[1])

def fill_glyph(ctx, glyph, params, x, y, w, rgb):
    ctx.save(); ctx.translate(x, y)
    ctx.transform(glyph_matrix(params, w))
    trace(ctx, lib[glyph]['ops'], lib[glyph]['m'])
    ctx.restore()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING); ctx.set_source_rgb(*rgb); ctx.fill()

def draw_composite(ctx, r, x, y, w, h, layers=(0, 1), l2bg=None):
    ctx.save(); ctx.rectangle(x, y, w, h); ctx.clip()
    g1, p1, invert = layer(r, 0)
    if 0 in layers:
        ctx.set_source_rgb(*((0, 0, 0) if invert else (1, 1, 1))); ctx.paint()
        fill_glyph(ctx, g1, p1, x, y, w, (1, 1, 1) if invert else (0, 0, 0))
    else:
        ctx.set_source_rgb(*l2bg); ctx.paint()
    if 1 in layers:
        g2, p2, col = layer(r, 1)
        fill_glyph(ctx, g2, p2, x, y, w, (1, 1, 1) if col else (0, 0, 0))
    ctx.restore()

def label(ctx, x, y, s, rgb=TXT, size=13, bold=True):
    ctx.select_font_face('DejaVu Sans', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size); ctx.set_source_rgb(*rgb); ctx.move_to(x, y); ctx.show_text(s)

def paint_gray(ctx, arr, x, y):
    h, w = arr.shape[:2]
    bgra = np.zeros((h, w, 4), np.uint8)
    if arr.ndim == 2: bgra[..., :3] = arr[..., None]
    else: bgra[..., :3] = arr
    bgra[..., 3] = 255
    surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_RGB24, w, h, w * 4)
    ctx.set_source_surface(surf, x, y); ctx.paint()

def glyph_card(ctx, r, k, x, y, size):
    glyph, params, mode = layer(r, k)
    center_x, center_y, crop_w, angle, flip = params
    ctx.save()
    ctx.rectangle(x, y, size, size); ctx.set_source_rgb(0.095, 0.095, 0.11); ctx.fill_preserve(); ctx.clip()
    factor = size / 340.0; off_x = x + size / 2 - 128 * factor; off_y = y + size / 2 - 128 * factor
    def gpath():
        ctx.save(); ctx.translate(off_x, off_y); ctx.scale(factor, factor)
        trace(ctx, lib[glyph]['ops'], lib[glyph]['m']); ctx.restore()
    gpath(); ctx.set_source_rgb(0.30, 0.30, 0.33); ctx.fill()
    f = -1.0 if flip > 0.5 else 1.0
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c * f, -s], [s * f, c]])
    corners = [np.array([center_x, center_y]) + crop_w * rot @ np.array(uv) for uv in [(-.5, -.375), (.5, -.375), (.5, .375), (-.5, .375)]]
    box_pts = [(off_x + q[0] * factor, off_y + q[1] * factor) for q in corners]
    ctx.new_path(); ctx.move_to(*box_pts[0])
    for q in box_pts[1:]: ctx.line_to(*q)
    ctx.close_path()
    ctx.save(); ctx.clip(); gpath(); ctx.set_source_rgb(*HI); ctx.fill(); ctx.restore()
    ctx.new_path(); ctx.move_to(*box_pts[0])
    for q in box_pts[1:]: ctx.line_to(*q)
    ctx.close_path(); ctx.set_source_rgb(*ACC[k]); ctx.set_line_width(2); ctx.stroke()
    ctx.move_to(*box_pts[0]); ctx.line_to(*box_pts[1]); ctx.set_line_width(5); ctx.stroke()
    ctx.restore()
    ang = math.degrees(angle) % 360; zoom = 204.8 / crop_w
    paint = ('paints white' if mode else 'paints black') if k else ('white on black' if mode else 'black on white')
    label(ctx, x, y + size + 20, f"{ang:.0f}°  ·  {zoom:.1f}× zoom" + ("  ·  mirrored" if flip > 0.5 else ""), HI, 13, False)
    label(ctx, x, y + size + 38, paint, TXT, 12, False)

def smooth(a, k=31):
    return np.convolve(np.pad(a, k // 2, mode='edge'), np.ones(k) / k, mode='valid')

def build_graph(R, x, y, w, h):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, VW, VH); ctx = cairo.Context(surf)
    ctx.rectangle(x, y, w, h); ctx.set_source_rgb(0.075, 0.075, 0.085); ctx.fill()
    a1 = 100 * (1 - smooth(R[:, 1])); a2 = 100 * (1 - smooth(R[:, 9]))
    start, hi_ = 80.0, 100.0
    for v in (85, 90, 95, 100):
        yy = y + h - (v - start) / (hi_ - start) * h
        ctx.move_to(x, yy); ctx.line_to(x + w, yy); ctx.set_source_rgba(1, 1, 1, 0.07); ctx.set_line_width(1); ctx.stroke()
        label(ctx, x + w + 6, yy + 4, f"{v}%", TXT, 10, False)
    for a, rgb, lw in ((a1, ACC[0], 1.3), (a2, ACC[1], 1.6)):
        n = len(a)
        for i in range(0, n, 3):
            px = x + i / (n - 1) * w; py = y + h - (np.clip(a[i], start, hi_) - start) / (hi_ - start) * h
            (ctx.move_to if i == 0 else ctx.line_to)(px, py)
        ctx.set_source_rgb(*rgb); ctx.set_line_width(lw); ctx.stroke()
    return surf

def main():
    R = np.load(sys.argv[1])
    F = np.load('frames320.npy', mmap_mode='r')
    n = len(R)
    GX, GY, GW, GH = RX, 870, 480, 140
    graph = build_graph(R, GX, GY, GW, GH)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH)
    ctx = cairo.Context(surf); ctx.set_antialias(cairo.ANTIALIAS_GOOD)
    tsurf = cairo.ImageSurface(cairo.FORMAT_RGB24, TW_, TH_); tctx = cairo.Context(tsurf)

    def frame(i):
        r = R[i]
        ctx.set_source_rgb(*BG); ctx.paint()
        label(ctx, MAIN[0], 45, "BAD APPLE!!", HI, 18)
        label(ctx, MAIN[0] + 140, 45, "but every frame is two Unicode characters, cropped, rotated and stacked", TXT, 15, False)
        draw_composite(ctx, r, *MAIN)
        ctx.rectangle(MAIN[0] - .5, MAIN[1] - .5, MAIN[2] + 1, MAIN[3] + 1); ctx.set_source_rgb(.2, .2, .22); ctx.set_line_width(1); ctx.stroke()

        orig = cv2.resize(np.asarray(F[i]), (TW_, TH_), interpolation=cv2.INTER_AREA)
        draw_composite(tctx, r, 0, 0, TW_, TH_); tsurf.flush()
        comp = np.frombuffer(tsurf.get_data(), np.uint8).reshape(TH_, TW_, 4)[..., 1]
        wrong = (orig > 127) != (comp > 127)
        diff = np.where((orig > 127)[..., None], np.array([60, 56, 56], np.uint8), np.array([22, 20, 20], np.uint8))
        diff = np.ascontiguousarray(np.broadcast_to(diff, (TH_, TW_, 3)).copy())
        diff[wrong] = (70, 70, 255)
        cells = [("ORIGINAL", RX, 70), ("WRONG PIXELS", RX + TW_ + 25, 70), ("LAYER 1", RX, 300), ("LAYER 2  (on top)", RX + TW_ + 25, 300)]
        for name, x, y in cells: label(ctx, x, y - 10, name, TXT, 12)
        paint_gray(ctx, orig, RX, 70)
        paint_gray(ctx, diff, RX + TW_ + 25, 70)
        draw_composite(ctx, r, RX, 300, TW_, TH_, layers=(0,))
        draw_composite(ctx, r, RX + TW_ + 25, 300, TW_, TH_, layers=(1,), l2bg=(0.33, 0.33, 0.36))
        for k, x in ((0, RX), (1, RX + TW_ + 25)):
            ctx.rectangle(x, 300, TW_, 3); ctx.set_source_rgb(*ACC[k]); ctx.fill()

        for k, x in ((0, RX), (1, RX + TW_ + 25)):
            glyph = layer(r, k)[0]
            label(ctx, x, 520, f"SOURCE {k + 1}   U+{lib[glyph]['cp']:04X}", ACC[k], 12)
            glyph_card(ctx, r, k, x, 530, TW_)

        ctx.set_source_surface(graph, 0, 0); ctx.paint()
        label(ctx, GX, GY - 12, "PIXELS MATCHED", TXT, 12)
        a1, a2 = 100 * (1 - R[i, 1]), 100 * (1 - R[i, 9])
        label(ctx, GX + 140, GY - 12, f"1 layer {a1:.1f}%", ACC[0], 12, False)
        label(ctx, GX + 270, GY - 12, f"2 layers {a2:.1f}%", ACC[1], 12, False)
        px = GX + i / (n - 1) * GW
        ctx.move_to(px, GY); ctx.line_to(px, GY + GH); ctx.set_source_rgb(*HI); ctx.set_line_width(1.5); ctx.stroke()
        mm, ss = divmod(i / 30, 60)
        label(ctx, GX, GY + GH + 22, f"{int(mm)}:{ss:04.1f}   frame {i + 1} / {n}", TXT, 12, False)
        surf.flush()

    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            frame(i); surf.write_to_png(f'peek/lay_{i}.png')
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
