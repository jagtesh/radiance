/* imaging.cpp -- PIL's Lanczos resize and alpha paste, and ATen's float bicubic resize.
 * The PIL routines follow Pillow's src/libImaging/Resample.c, Convert.c, and Paste.c. */
#include "mm/imaging.h"
#include "util/simd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace rad {
namespace mm {

namespace {

constexpr int kPrecision = 32 - 8 - 2;

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= M_PI;
    return std::sin(x) / x;
}

double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

/* PIL's BILINEAR filter: a triangle of support 1. */
double triangle(double x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
}

/* One axis: for each output index its first input index, its tap count, and `ksize` fixed-point
 * coefficients. */
struct Axis {
    int ksize = 0;
    std::vector<int> bounds;   /* [out, 2]: xmin, count */
    std::vector<int> kk;       /* [out, ksize] */
};

Axis coeffs(int in_size, int out_size, bool bilinear) {
    Axis a;
    const double scale = (double)in_size / (double)out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = (bilinear ? 1.0 : 3.0) * filterscale;
    a.ksize = (int)std::ceil(support) * 2 + 1;
    a.bounds.assign((size_t)out_size * 2, 0);
    a.kk.assign((size_t)out_size * a.ksize, 0);
    std::vector<double> k((size_t)a.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x = 0;
        for (; x < xmax; ++x) {
            const double t = (x + xmin - center + 0.5) * ss;
            const double w = bilinear ? triangle(t) : lanczos(t);
            k[(size_t)x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; ++x)
            if (ww != 0.0) k[(size_t)x] /= ww;
        for (; x < a.ksize; ++x) k[(size_t)x] = 0.0;
        a.bounds[(size_t)xx * 2] = xmin;
        a.bounds[(size_t)xx * 2 + 1] = xmax;
        for (x = 0; x < a.ksize; ++x) {
            const double v = k[(size_t)x] * (double)(1 << kPrecision);
            a.kk[(size_t)xx * a.ksize + x] = v < 0 ? (int)(-0.5 + v) : (int)(0.5 + v);
        }
    }
    return a;
}

inline uint8_t clip8(int v) {
    if (v >= (1 << kPrecision << 8)) return 255;
    if (v <= 0) return 0;
    return (uint8_t)(v >> kPrecision);
}

inline unsigned muldiv255(unsigned a, unsigned b) {
    const unsigned t = a * b + 128;
    return ((t >> 8) + t) >> 8;
}

}  /* namespace */

static void resize_rgba(const FrameRGBA& src, int32_t w, int32_t h, bool bilinear, FrameRGBA* out);

void resize_lanczos_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, false, out);
}

void resize_bilinear_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, true, out);
}

static void resize_rgba(const FrameRGBA& src, int32_t w, int32_t h, bool bilinear, FrameRGBA* out) {
    const int iw = src.w, ih = src.h;
    /* Image.resize returns a copy at the same size. The premultiplied round trip below is not
     * lossless where alpha is below 255. */
    if (w == iw && h == ih) {
        *out = src;
        return;
    }
    /* RGBA -> RGBa: the colour premultiplied by the alpha */
    std::vector<uint8_t> pre((size_t)iw * ih * 4);
    for (size_t i = 0; i < (size_t)iw * ih; ++i) {
        const unsigned al = src.rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) pre[i * 4 + c] = (uint8_t)muldiv255(src.rgba[i * 4 + c], al);
        pre[i * 4 + 3] = (uint8_t)al;
    }
    const bool horiz = w != iw, vert = h != ih;
    const Axis ax = coeffs(iw, w, bilinear), ay = coeffs(ih, h, bilinear);
    /* the rows the vertical pass reads */
    const int y_first = ay.bounds[0];
    const int y_last = ay.bounds[(size_t)(h - 1) * 2] + ay.bounds[(size_t)(h - 1) * 2 + 1];
    std::vector<uint8_t> tmp;
    const uint8_t* rows = pre.data();
    int rw = iw, row0 = 0;
    /* Both passes sum each output byte's taps in integers (any order gives the same sum), a row
     * of outputs at a time: the vertical pass straight off the rows, the horizontal one off a
     * transposed copy, so that its taps are rows too. */
    const int32_t bias = 1 << (kPrecision - 1);
    std::vector<int32_t> acc;
    if (horiz) {
        const int th = vert ? y_last - y_first : ih;
        const int off = vert ? y_first : 0;
        tmp.assign((size_t)w * th * 4, 0);
        /* kRows rows at a time, transposed so that pixel x's kRows RGBa values are contiguous. */
        constexpr int kRows = 16;
        std::vector<uint32_t> cols((size_t)iw * kRows);
        acc.resize((size_t)kRows * 4);
        for (int y0 = 0; y0 < th; y0 += kRows) {
            const int rb = std::min(kRows, th - y0);
            for (int r = 0; r < rb; ++r) {
                const uint8_t* sr = pre.data() + (size_t)(y0 + r + off) * iw * 4;
                for (int x = 0; x < iw; ++x) std::memcpy(&cols[(size_t)x * rb + r], sr + (size_t)x * 4, 4);
            }
            const uint8_t* cb = (const uint8_t*)cols.data();
            for (int xx = 0; xx < w; ++xx) {
                const int xmin = ax.bounds[(size_t)xx * 2], xn = ax.bounds[(size_t)xx * 2 + 1];
                const int* k = &ax.kk[(size_t)xx * ax.ksize];
                std::fill(acc.begin(), acc.begin() + rb * 4, bias);
                for (int x = 0; x < xn; ++x)
                    simd::axpy_u8_i32(acc.data(), cb + (size_t)(xmin + x) * rb * 4, k[x], (int64_t)rb * 4);
                for (int r = 0; r < rb; ++r)
                    for (int c = 0; c < 4; ++c)
                        tmp[((size_t)(y0 + r) * w + xx) * 4 + c] = clip8(acc[(size_t)r * 4 + c]);
            }
        }
        rows = tmp.data();
        rw = w;
        row0 = vert ? y_first : 0;
    }
    std::vector<uint8_t> res;
    if (vert) {
        res.assign((size_t)rw * h * 4, 0);
        acc.resize((size_t)rw * 4);
        for (int yy = 0; yy < h; ++yy) {
            const int ymin = ay.bounds[(size_t)yy * 2] - row0, yn = ay.bounds[(size_t)yy * 2 + 1];
            const int* k = &ay.kk[(size_t)yy * ay.ksize];
            std::fill(acc.begin(), acc.end(), bias);
            for (int y = 0; y < yn; ++y)
                simd::axpy_u8_i32(acc.data(), rows + (size_t)(y + ymin) * rw * 4, k[y], (int64_t)rw * 4);
            uint8_t* o = res.data() + (size_t)yy * rw * 4;
            for (size_t i = 0; i < (size_t)rw * 4; ++i) o[i] = clip8(acc[i]);
        }
    } else {
        res.assign(rows, rows + (size_t)rw * (horiz ? h : ih) * 4);
    }
    /* RGBa -> RGBA */
    out->w = w;
    out->h = h;
    out->rgba.resize((size_t)w * h * 4);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        const unsigned al = res[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned v = res[i * 4 + c];
            out->rgba[i * 4 + c] =
                (al == 255 || al == 0) ? (uint8_t)v : (uint8_t)std::min(255u, (255u * v) / al);
        }
        out->rgba[i * 4 + 3] = (uint8_t)al;
    }
}

void resize_lanczos_rgb(const Frame& src, int32_t w, int32_t h, Frame* out) {
    /* At alpha 255 the premultiply and the divide back are the identity. */
    FrameRGBA pre;
    pre.w = src.w;
    pre.h = src.h;
    pre.rgba.resize((size_t)src.w * src.h * 4);
    for (size_t i = 0; i < (size_t)src.w * src.h; ++i) {
        for (int c = 0; c < 3; ++c) pre.rgba[i * 4 + c] = src.rgb[i * 3 + c];
        pre.rgba[i * 4 + 3] = 255;
    }
    FrameRGBA post;
    resize_lanczos_rgba(pre, w, h, &post);
    out->w = post.w;
    out->h = post.h;
    out->rgb.resize((size_t)post.w * post.h * 3);
    for (size_t i = 0; i < (size_t)post.w * post.h; ++i)
        for (int c = 0; c < 3; ++c) out->rgb[i * 3 + c] = post.rgba[i * 4 + c];
}

void composite_white(const FrameRGBA& src, Frame* out) {
    out->w = src.w;
    out->h = src.h;
    out->rgb.resize((size_t)src.w * src.h * 3);
    for (size_t i = 0; i < (size_t)src.w * src.h; ++i) {
        const unsigned a = src.rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned t = src.rgba[i * 4 + c] * a + 255u * (255u - a) + 128u;
            out->rgb[i * 3 + c] = (uint8_t)(((t >> 8) + t) >> 8);
        }
    }
}

/* ATen's antialiased bicubic (Keys, a = -0.5) on float, one axis: output i reads inputs
 * [lo, lo + n) at the filter's normalised weights, the support widened by the scale when
 * shrinking. */
namespace {
struct AaTaps { std::vector<int32_t> lo, n; std::vector<float> w; int32_t width = 0; };
/* ATen's polynomial, each multiply and add rounded (this file is built -ffp-contract=off), or with
 * --resize-fma every multiply-add fused like the taps' sums (simd::resize_fma). */
inline float aa_cubic(float x, bool fused) {
    const float a = -0.5f;
    x = std::fabs(x);
    if (fused) {
        if (x < 1.0f) return std::fma(std::fma(a + 2.0f, x, -(a + 3.0f)) * x, x, 1.0f);
        if (x < 2.0f) return std::fma(std::fma(std::fma(a, x, -5.0f * a), x, 8.0f * a), x, -4.0f * a);
        return 0.0f;
    }
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}
AaTaps aa_taps_f32(int32_t in, int32_t out) {
    const bool fused = simd::resize_fma();
    AaTaps t;
    const float scale = (float)in / (float)out;
    const float support = scale >= 1.0f ? 2.0f * scale : 2.0f;
    const float inv = scale >= 1.0f ? 1.0f / scale : 1.0f;
    t.width = (int32_t)std::ceil(support) * 2 + 1;
    t.lo.resize((size_t)out);
    t.n.resize((size_t)out);
    t.w.assign((size_t)out * t.width, 0.0f);
    for (int32_t i = 0; i < out; ++i) {
        const float center = scale * ((float)i + 0.5f);
        const int32_t lo = std::max((int32_t)(center - support + 0.5f), 0);
        const int32_t n = std::min((int32_t)(center + support + 0.5f), in) - lo;
        float* w = &t.w[(size_t)i * t.width];
        float total = 0.0f;
        for (int32_t j = 0; j < n && j < t.width; ++j) {
            w[j] = aa_cubic(((float)(j + lo) - center + 0.5f) * inv, fused);
            total += w[j];
        }
        for (int32_t j = 0; j < n && j < t.width; ++j) w[j] = total != 0.0f ? w[j] / total : 0.0f;
        t.lo[(size_t)i] = lo;
        t.n[(size_t)i] = std::min(n, t.width);
    }
    return t;
}
}  /* namespace */

void resize_bicubic_aa_f32(const Frame& in, int32_t w, int32_t h, std::vector<float>* out,
                          bool unit_input) {
    const float divisor = unit_input ? 255.0f : 1.0f;
    float unit[256];   /* float(v) / divisor for every byte, the values the division gives */
    for (int v = 0; v < 256; ++v) unit[v] = float(v) / divisor;
    /* The source as floats: only the vertical-only resize reads it whole; the horizontal pass
     * converts its row blocks as it transposes them. */
    std::vector<float> src;
    if (w == in.w) {
        src.resize((size_t)in.w * in.h * 3);
        for (size_t i = 0; i < src.size(); ++i) src[i] = unit[in.rgb[i]];
    }
    /* Width first, then height; a side that keeps its size is skipped (its taps are the identity).
     * Each output sums its taps in order from 0.0f, a multiply and an add per tap (simd::axpy_f32),
     * a row of outputs at a time: the vertical pass straight off the rows, the horizontal one off a
     * transposed copy. */
    std::vector<float> mid;
    const std::vector<float>* cur = &src;
    int32_t cw = in.w;
    if (w != in.w) {
        const AaTaps t = aa_taps_f32(in.w, w);
        mid.assign((size_t)w * in.h * 3, 0.0f);
        /* kRows rows at a time, transposed so that pixel x's kRows * 3 values are contiguous
         * (cols[x * span + r * 3 + c]); the block stays in cache. */
        constexpr int32_t kRows = 16;
        std::vector<float> cols((size_t)in.w * kRows * 3), acc((size_t)kRows * 3);
        for (int32_t y0 = 0; y0 < in.h; y0 += kRows) {
            const int32_t rb = std::min(kRows, in.h - y0);
            const size_t span = (size_t)rb * 3;
            for (int32_t r = 0; r < rb; ++r) {
                const uint8_t* sr = &in.rgb[(size_t)(y0 + r) * in.w * 3];
                for (int32_t x = 0; x < in.w; ++x) {
                    float* d = &cols[(size_t)x * span + (size_t)r * 3];
                    d[0] = unit[sr[(size_t)x * 3]];
                    d[1] = unit[sr[(size_t)x * 3 + 1]];
                    d[2] = unit[sr[(size_t)x * 3 + 2]];
                }
            }
            for (int32_t x = 0; x < w; ++x) {
                std::fill(acc.begin(), acc.begin() + (ptrdiff_t)span, 0.0f);
                const float* wt = &t.w[(size_t)x * t.width];
                for (int32_t j = 0; j < t.n[(size_t)x]; ++j)
                    simd::axpy_f32(acc.data(), &cols[(size_t)(t.lo[(size_t)x] + j) * span], wt[j], (int64_t)span);
                for (int32_t r = 0; r < rb; ++r)
                    std::memcpy(&mid[((size_t)(y0 + r) * w + x) * 3], &acc[(size_t)r * 3], 12);
            }
        }
        cur = &mid;
        cw = w;
    }
    if (h != in.h) {
        const AaTaps t = aa_taps_f32(in.h, h);
        const size_t row = (size_t)cw * 3;
        out->assign(row * h, 0.0f);
        for (int32_t y = 0; y < h; ++y) {
            const float* wt = &t.w[(size_t)y * t.width];
            float* acc = out->data() + (size_t)y * row;
            for (int32_t j = 0; j < t.n[(size_t)y]; ++j)
                simd::axpy_f32(acc, cur->data() + (size_t)(t.lo[(size_t)y] + j) * row, wt[j], (int64_t)row);
        }
        return;
    }
    *out = cur == &mid ? std::move(mid) : std::move(src);
}

}  /* namespace mm */
}  /* namespace rad */
