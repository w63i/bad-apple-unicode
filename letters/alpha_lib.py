import pickle, string, numpy as np, cairocffi as cairo
from fontTools.ttLib import TTFont
from fontTools.pens.boundsPen import BoundsPen
from glyphs import OpsPen, trace, S
f = TTFont('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-bold.otf')
cm, glyph_ids = f.getBestCmap(), f.getGlyphSet()
lib = []; bms = []
for letter in string.ascii_uppercase + string.ascii_lowercase:
    name = cm[ord(letter)]; pen = OpsPen(glyph_ids); glyph_ids[name].draw(pen); bp = BoundsPen(glyph_ids); glyph_ids[name].draw(bp)
    x0, y0, x1, y1 = bp.bounds; k = 0.8 * S / max(x1 - x0, y1 - y0); center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    m = (k, 0, 0, -k, S / 2 - k * center_x, S / 2 + k * center_y)
    lib.append(dict(cp=ord(letter), font=0, fontname='TeX Gyre Heros Bold', ops=pen.ops, m=m))
    surf = cairo.ImageSurface(cairo.FORMAT_A8, S, S); c = cairo.Context(surf); trace(c, pen.ops, m); c.fill(); surf.flush()
    bms.append(np.frombuffer(surf.get_data(), np.uint8).reshape(S, surf.get_stride())[:, :S].copy())
pickle.dump(lib, open('lib.pkl', 'wb')); np.save('bms.npy', np.array(bms)); np.save('curve_ratio.npy', np.ones(len(lib)))
print(len(lib))
