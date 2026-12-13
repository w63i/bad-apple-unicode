import ctypes, numpy as np
lib = ctypes.CDLL('./libfit.so')
F = np.ctypeslib.ndpointer
lib.eval_err.restype = ctypes.c_float
lib.eval_err.argtypes = [ctypes.c_int, F(np.float64), ctypes.c_int, F(np.float32), ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.refine.restype = ctypes.c_float
lib.refine.argtypes = [ctypes.c_int, F(np.float64), ctypes.c_int, F(np.float32), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double]
lib.eval_many.argtypes = [ctypes.c_int, F(np.int32), F(np.float64), F(np.int32), F(np.float32), ctypes.c_int, ctypes.c_int, F(np.float32)]
_keep = []
def init():
    m = np.ascontiguousarray(np.load('mips.npy', mmap_mode='r'))
    _keep.append(m)
    lib.set_mips(m.ctypes.data_as(ctypes.c_void_p))
def render(glyph, params, invert, fw, fh):
    out = np.zeros(fw*fh, np.float32); fr = np.zeros(fw*fh, np.float32)
    lib.eval_err(int(glyph), np.asarray(params, np.float64), int(invert), fr, fw, fh, out.ctypes.data)
    return out.reshape(fh, fw)
lib.set_ctx.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
def ctx(mode=0, base=None, over=None, oc=1.0):
    global _ctxref
    _ctxref = (base, over)
    lib.set_ctx(mode, None if base is None else base.ctypes.data, None if over is None else over.ctypes.data, oc)
def raw(glyph, params, fw, fh):
    lib.set_ctx(0, None, None, 1.0)
    return np.ascontiguousarray(render(glyph, params, 0, fw, fh).ravel())
lib.set_wmin.argtypes = [ctypes.c_double]
lib.set_flags.argtypes = [ctypes.c_int, ctypes.c_int]
lib.set_whole.argtypes = [ctypes.c_int, ctypes.c_void_p]
lib.project_one.argtypes = [ctypes.c_int, F(np.float64)]
lib.inside_one.argtypes = [ctypes.c_int, F(np.float64)]
def whole(on=True):
    bb = np.ascontiguousarray(np.load('bbox.npy'), np.float32); _keep.append(bb)
    lib.set_whole(1 if on else 0, bb.ctypes.data)
