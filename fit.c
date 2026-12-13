#include <math.h>
#include <stdint.h>
#include <string.h>

#define S 256
#define NL 6
static const int LOFF[NL] = {0, 65536, 81920, 86016, 87040, 87296};
#define GSTRIDE 87360
static const uint8_t *MIPS = 0;
static int REQEDGE = 0, REQINSIDE = 1, WHOLE = 0;
static const float *BBOX = 0;
void set_whole(int on, const float *bb) { WHOLE = on; BBOX = bb; }
static int CURG = 0;

void set_mips(const uint8_t *p) { MIPS = p; }
static int MODE = 0; static const float *BASE = 0, *OVER = 0; static float OC = 1;
void set_ctx(int mode, const float *base, const float *over, float oc) { MODE = mode; BASE = base; OVER = over; OC = oc; }

static inline float samp(const uint8_t *m, int n, float x, float y) {
    x -= 0.5f; y -= 0.5f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x - x0, fy = y - y0;
    float v00 = 0, v10 = 0, v01 = 0, v11 = 0;
    if (y0 >= 0 && y0 < n) {
        if (x0 >= 0 && x0 < n) v00 = m[y0 * n + x0];
        if (x0 + 1 >= 0 && x0 + 1 < n) v10 = m[y0 * n + x0 + 1];
    }
    if (y0 + 1 >= 0 && y0 + 1 < n) {
        if (x0 >= 0 && x0 < n) v01 = m[(y0 + 1) * n + x0];
        if (x0 + 1 >= 0 && x0 + 1 < n) v11 = m[(y0 + 1) * n + x0 + 1];
    }
    return ((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy) * (1.0f / 255.0f);
}
float eval_err(int g, const double *p, int inv, const float *frame, int fw, int fh, float *out) {
    const uint8_t *base = MIPS + (size_t)g * GSTRIDE;
    double cx = p[0], cy = p[1], W = p[2], th = p[3];
    double fl = p[4] > 0.5 ? -1.0 : 1.0;
    double c = cos(th), s = sin(th);
    double m00 = c * fl, m01 = -s, m10 = s * fl, m11 = c;
    double px = W / fw;
    double lf = log2(px > 1e-6 ? px : 1e-6);
    if (lf < 0) lf = 0;
    if (lf > NL - 1.001) lf = NL - 1.001;
    int L = (int)lf; float t = (float)(lf - L);
    const uint8_t *mA = base + LOFF[L], *mB = base + LOFF[L + 1];
    int nA = S >> L, nB = S >> (L + 1);
    float sA = 1.0f / (1 << L), sB = 1.0f / (1 << (L + 1));
    double err = 0, inksum = 0;
    for (int j = 0; j < fh; j++) {
        double v = (j + 0.5) / fw - 0.5 * fh / fw;
        for (int i = 0; i < fw; i++) {
            double u = (i + 0.5) / fw - 0.5;
            float gx = (float)(cx + W * (m00 * u + m01 * v));
            float gy = (float)(cy + W * (m10 * u + m11 * v));
            float a = samp(mA, nA, gx * sA, gy * sA);
            if (t > 0.01f) a = a * (1 - t) + samp(mB, nB, gx * sB, gy * sB) * t;
            inksum += a;
            int k = j * fw + i;
            if (MODE == 1) { float c = inv ? 0.0f : 1.0f; a = BASE[k] * (1 - a) + c * a; }
            else { if (inv) a = 1.0f - a; if (MODE == 2) a = a * (1 - OVER[k]) + OC * OVER[k]; }
            if (out) out[j * fw + i] = a;
            if (MODE == 3) {
                float d = a * BASE[k] - frame[k];
                float m = (a + OVER[k]) * (1.0f / 3.0f);
                err += d * d + OC * (1.0f - frame[k]) * m * m;
                continue;
            }
            float d = a - frame[j * fw + i];
            err += d * d;
        }
    }
    if (REQEDGE) { double fr = inksum / (fw * fh); if (fr < 0.01 || fr > 0.99) return 1e9f; }
    return (float)(err / (fw * fh));
}
static double WMIN = 8;
void set_flags(int edge, int ins) { REQEDGE = edge; REQINSIDE = ins; }
void set_wmin(double w) { WMIN = w; }
static void project(double *p) {
    if (WHOLE) {
        const float *b = BBOX + 4 * CURG;
        double c = cos(p[3]), s = sin(p[3]), ac = fabs(c), as = fabs(s);
        double fl = p[4] > 0.5 ? -1.0 : 1.0;
        double ex = b[2] * ac + b[3] * as, ey = b[2] * as + b[3] * ac;
        double wmin = fmax(2 * ex, ey / 0.375) * 1.0005;
        if (p[2] < wmin) p[2] = wmin;
        if (p[2] > 6000) p[2] = 6000;
        double W = p[2];
        double dx = b[0] - p[0], dy = b[1] - p[1];
        double ux = fl * (c * dx + s * dy) / W, uy = (-s * dx + c * dy) / W;
        double mx = 0.5 - ex / W, my = 0.375 - ey / W;
        if (ux > mx) ux = mx; if (ux < -mx) ux = -mx;
        if (uy > my) uy = my; if (uy < -my) uy = -my;
        double mx2 = fl * ux, my2 = uy;
        p[0] = b[0] - W * (c * mx2 - s * my2);
        p[1] = b[1] - W * (s * mx2 + c * my2);
        return;
    }
    if (p[2] < WMIN) p[2] = WMIN;
    if (!REQINSIDE) return;
    double c = fabs(cos(p[3])), s = fabs(sin(p[3]));
    double ex = 0.5 * c + 0.375 * s, ey = 0.5 * s + 0.375 * c;
    double wmax = fmin(S / (2 * ex), S / (2 * ey));
    if (p[2] > wmax) p[2] = wmax;
    double hx = p[2] * ex, hy = p[2] * ey;
    if (p[0] < hx) p[0] = hx; if (p[0] > S - hx) p[0] = S - hx;
    if (p[1] < hy) p[1] = hy; if (p[1] > S - hy) p[1] = S - hy;
}
static int inside(const double *p) {
    if (WHOLE) {
        const float *b = BBOX + 4 * CURG;
        double c = cos(p[3]), s = sin(p[3]), ac = fabs(c), as = fabs(s);
        double fl = p[4] > 0.5 ? -1.0 : 1.0, W = p[2];
        if (W > 6000) return 0;
        double ex = (b[2] * ac + b[3] * as) / W, ey = (b[2] * as + b[3] * ac) / W;
        double dx = b[0] - p[0], dy = b[1] - p[1];
        double ux = fl * (c * dx + s * dy) / W, uy = (-s * dx + c * dy) / W;
        return fabs(ux) + ex <= 0.5 + 1e-6 && fabs(uy) + ey <= 0.375 + 1e-6;
    }
    if (!REQINSIDE) return p[2] >= WMIN - 1e-6;
    double c = fabs(cos(p[3])), s = fabs(sin(p[3]));
    double hx = p[2] * (0.5 * c + 0.375 * s), hy = p[2] * (0.5 * s + 0.375 * c);
    return p[2] >= WMIN - 1e-6 && p[0] - hx >= -1e-6 && p[0] + hx <= S + 1e-6 && p[1] - hy >= -1e-6 && p[1] + hy <= S + 1e-6;
}

void eval_many(int n, const int *gs, const double *ps, const int *invs, const float *frame, int fw, int fh, float *errs) {
    for (int k = 0; k < n; k++) { double q[5]; memcpy(q, ps + 5 * k, sizeof q); CURG = gs[k]; project(q); errs[k] = eval_err(gs[k], q, invs[k], frame, fw, fh, 0); }
}
float refine(int g, double *p, int inv, const float *frame, int fw, int fh, int maxeval, double step0) {
    CURG = g; project(p);
    float best = eval_err(g, p, inv, frame, fw, fh, 0);
    double st[4] = {p[2] * 0.12 * step0, p[2] * 0.12 * step0, 0.12 * step0, 0.12 * step0};
    int ne = 1;
    while (ne < maxeval) {
        int improved = 0;
        for (int d = 0; d < 4 && ne < maxeval; d++) {
            for (int sg = -1; sg <= 1; sg += 2) {
                double q[5]; memcpy(q, p, sizeof q);
                if (d == 0) q[0] += sg * st[0];
                else if (d == 1) q[1] += sg * st[1];
                else if (d == 2) { q[2] *= exp(sg * st[2]); if (q[2] < 8) q[2] = 8; if (q[2] > 6000) q[2] = 6000; }
                else q[3] += sg * st[3];
                if (!inside(q)) continue;
                float e = eval_err(g, q, inv, frame, fw, fh, 0); ne++;
                if (e < best) { best = e; memcpy(p, q, sizeof q); improved = 1; break; }
            }
        }
        if (!improved) {
            st[0] *= 0.5; st[1] *= 0.5; st[2] *= 0.5; st[3] *= 0.5;
            if (st[2] < 0.004) break;
        }
        st[0] = st[1] = fmax(st[0], 0) ;
    }
    return best;
}

void project_one(int g, double *p) { CURG = g; project(p); }
int inside_one(int g, const double *p) { CURG = g; return inside(p); }
