import pickle, random, unicodedata
import numpy as np, cairocffi as cairo, cv2
from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen

S = 256

def load(path, want=None):
    if path.endswith('.ttc'):
        col = TTCollection(path)
        for f in col.fonts:
            fam = f['name'].getDebugName(1) or ''
            if want is None or want in fam:
                return f
        return col.fonts[0]
    return TTFont(path)

FONTS = [
    ('DejaVu Sans Bold', load('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')),
    ('DejaVu Sans', load('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')),
    ('Noto Sans CJK SC Black', load('/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc', 'SC')),
    ('FreeSerif', load('/usr/share/fonts/truetype/freefont/FreeSerif.ttf')),
]
CJK_FONT = 2

class OpsPen(BasePen):
    def __init__(self, glyph_ids):
        super().__init__(glyph_ids); self.ops = []; self.cur = (0, 0)
    def _moveTo(self, pt): self.ops.append(('M', *pt)); self.cur = pt
    def _lineTo(self, pt): self.ops.append(('L', *pt)); self.cur = pt
    def _curveToOne(self, a, b, c): self.ops.append(('C', *a, *b, *c)); self.cur = c
    def _qCurveToOne(self, a, b):
        p0 = self.cur
        c1 = (p0[0] + 2/3*(a[0]-p0[0]), p0[1] + 2/3*(a[1]-p0[1]))
        c2 = (b[0] + 2/3*(a[0]-b[0]), b[1] + 2/3*(a[1]-b[1]))
        self._curveToOne(c1, c2, b)
    def _closePath(self): self.ops.append(('Z',))
    def _endPath(self): self.ops.append(('Z',))

def trace(ctx, ops, m):
    a, b, c, d, score, f = m
    T = lambda x, y: (a*x + c*y + score, b*x + d*y + f)
    for op in ops:
        if op[0] == 'M': ctx.move_to(*T(op[1], op[2]))
        elif op[0] == 'L': ctx.line_to(*T(op[1], op[2]))
        elif op[0] == 'C': ctx.curve_to(*T(op[1], op[2]), *T(op[3], op[4]), *T(op[5], op[6]))
        else: ctx.close_path()

def candidates():
    r = []
    rng = lambda a, b: list(range(a, b + 1))
    for a, b in [(0x21, 0x7E), (0xA1, 0x17F), (0x180, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF),
                 (0x530, 0x58F), (0x5D0, 0x5EA), (0x600, 0x6FF), (0x10A0, 0x10FF), (0x1E00, 0x1EFF),
                 (0x2100, 0x214F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2300, 0x23FF), (0x2460, 0x24FF),
                 (0x2500, 0x257F), (0x2580, 0x259F), (0x25A0, 0x25FF), (0x2600, 0x26FF), (0x2700, 0x27BF),
                 (0x27C0, 0x27EF), (0x2900, 0x297F), (0x2980, 0x29FF), (0x2A00, 0x2AFF), (0x2B00, 0x2BFF),
                 (0x2E80, 0x2EFF), (0x2F00, 0x2FDF), (0x3000, 0x303F), (0x3040, 0x30FF), (0x3100, 0x312F),
                 (0x3200, 0x32FF), (0xA000, 0xA48F), (0x16A0, 0x16FF), (0x1200, 0x137F), (0x13A0, 0x13FF)]:
        r += rng(a, b)
    random.seed(7)
    r += random.sample(rng(0x4E00, 0x9FFF), 1600)
    r += random.sample(rng(0xAC00, 0xD7A3), 150)
    return r

def main():
    lib = []
    cmaps = [f.getBestCmap() for _, f in FONTS]
    gsets = [f.getGlyphSet() for _, f in FONTS]
    for cp in candidates():
        cat = unicodedata.category(chr(cp)) if cp < 0x110000 else 'Cn'
        if cat[0] in 'MCZ': continue
        order = [CJK_FONT] + [i for i in range(len(FONTS)) if i != CJK_FONT] if 0x2E80 <= cp else range(len(FONTS))
        for frame_idx in order:
            name = cmaps[frame_idx].get(cp)
            if not name: continue
            pen = OpsPen(gsets[frame_idx]); gsets[frame_idx][name].draw(pen)
            bp = BoundsPen(gsets[frame_idx]); gsets[frame_idx][name].draw(bp)
            if not pen.ops or bp.bounds is None: continue
            x0, y0, x1, y1 = bp.bounds
            w, h = x1 - x0, y1 - y0
            if max(w, h) <= 0: continue
            k = 0.8 * S / max(w, h)

            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
            m = (k, 0, 0, -k, S/2 - k*center_x, S/2 + k*center_y)
            lib.append(dict(cp=cp, font=frame_idx, fontname=FONTS[frame_idx][0], ops=pen.ops, m=m))
            break

    bms = np.zeros((len(lib), S, S), np.uint8)
    for i, glyph in enumerate(lib):
        surf = cairo.ImageSurface(cairo.FORMAT_A8, S, S)
        ctx = cairo.Context(surf)
        trace(ctx, glyph['ops'], glyph['m']); ctx.set_fill_rule(cairo.FILL_RULE_WINDING); ctx.fill()
        a = np.frombuffer(surf.get_data(), np.uint8).reshape(S, surf.get_stride())[:, :S]
        bms[i] = a
    ink = bms.reshape(len(lib), -1).mean(1) / 255
    keep = ink > 0.02
    small = np.stack([cv2.resize(b, (24, 24), interpolation=cv2.INTER_AREA) for b in bms]).reshape(len(lib), -1).astype(np.float32) / 255
    sel = []
    for i in np.where(keep)[0]:
        if sel:
            d = ((small[sel] - small[i]) ** 2).mean(1)
            if d.min() < 0.004: continue
        sel.append(i)
    lib = [lib[i] for i in sel]; bms = bms[sel]
    print('glyphs:', len(lib), 'by font:', np.bincount([glyph['font'] for glyph in lib]))
    pickle.dump(lib, open('lib.pkl', 'wb'))
    np.save('bms.npy', bms)

    n = min(400, len(lib)); idx = np.linspace(0, len(lib) - 1, n).astype(int)
    tiles = [255 - cv2.resize(bms[i], (48, 48), interpolation=cv2.INTER_AREA) for i in idx]
    rows = [np.hstack(tiles[r*20:(r+1)*20]) for r in range(n // 20)]
    cv2.imwrite('peek/sheet.png', np.vstack(rows))

if __name__ == '__main__':
    main()
