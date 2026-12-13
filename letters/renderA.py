import sys, subprocess, numpy as np, cv2, cairocffi as cairo
from render2 import lib, paint_gray
from renderN import composite, card, uname, OLD, NEW

VW, VH, NL = 1920, 1080, 10
CW, CH = 240, 144

def face(ctx, b, size):
    ctx.select_font_face('TeX Gyre Heros', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if b else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)

def main():
    S = np.load(sys.argv[1]); F = np.load('frames320.npy', mmap_mode='r'); n = len(S)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, VW, VH); ctx = cairo.Context(surf)
    def frame(i):
        layers = S[i, :NL]
        composite(ctx, layers, 0, 0, 1440, 1080)
        paint_gray(ctx, cv2.resize(np.asarray(F[i]), (480, 360), interpolation=cv2.INTER_LINEAR), 1440, 0)
        for j in range(NL):
            x = 1440 + (j % 2) * CW; y = 360 + (j // 2) * CH
            card(ctx, layers[j], x, y, CW, CH - 22, OLD, 1.5)
            ctx.rectangle(x, y + CH - 22, CW, 22); ctx.set_source_rgb(0.09, 0.09, 0.105); ctx.fill()
            cp = lib[int(layers[j, 0])]['cp']
            face(ctx, True, 11); ctx.set_source_rgb(*NEW); ctx.move_to(x + 10, y + CH - 8); ctx.show_text(f"{j + 1}")
            face(ctx, False, 11); ctx.set_source_rgb(0.85, 0.85, 0.88); ctx.move_to(x + 28, y + CH - 8); ctx.show_text(uname(cp))
        ctx.set_source_rgb(0.05, 0.05, 0.06)
        ctx.rectangle(1439, 0, 2, 1080); ctx.fill()
        for r in range(6): ctx.rectangle(1440, 360 + r * CH - 1, 480, 2); ctx.fill()
        ctx.rectangle(1440 + CW - 1, 360, 2, 720); ctx.fill()

        h = 40; ctx.rectangle(1440, 360 - h, 480, h); ctx.set_source_rgba(0, 0, 0, 0.66); ctx.fill()
        letters = '  '.join(chr(lib[int(L[0])]['cp']) for L in layers)
        face(ctx, True, 24); tw = ctx.text_extents(letters)[4]
        ctx.set_source_rgb(0.97, 0.97, 0.98); ctx.move_to(1440 + (480 - tw) / 2, 360 - 12); ctx.show_text(letters)
        surf.flush()
    if len(sys.argv) > 3 and sys.argv[2] == 'stills':
        for i in [int(x) for x in sys.argv[3].split(',')]:
            frame(i); surf.write_to_png(f'peek/A_{i}.png')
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
