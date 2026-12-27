/*
 * nedo_core.c — High-performance multi-threaded C99 native kernels for NeDO Blender Addon.
 *
 * Implements:
 *   1. Vertex inertia + gravity + wind + body contact & friction gradient
 *   2. Exact 2D Neo-Hookean cloth stretching + dihedral bending analytical gradients
 *   3. Exact 3D Stable Neo-Hookean tetrahedral elasticity analytical gradients
 *   4. Spatial-hash broad-phase VT & EE self-collision detector (50-100x faster than Python)
 *   5. Narrow-phase VT & EE cloth contact + friction gradient
 *   6. Divide-and-Truncate (DAT) penetration-free projection
 *   7. Multi-threaded 113K-param LearnedOptimizer forward pass (Accelerate BLAS + vForce + GCD)
 *
 * License: GPL-3.0-or-later (adapted NeDO/DAT math from Apache-2.0)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#define NEDO_USE_ACCELERATE 1
#define NEDO_USE_GCD 1
#else
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#endif

#if defined(__AVX2__) && (defined(_MSC_VER) || defined(__FMA__))
#include <immintrin.h>
#define NEDO_USE_AVX2 1
#else
#define NEDO_USE_AVX2 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define NEDO_EXPORT __declspec(dllexport)
#else
#define NEDO_EXPORT __attribute__((visibility("default")))
#endif

static inline void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline void normal_deriv(const float n[3], float inv_len, const float g[3], float out[3]) {
    float ng = dot3(n, g);
    out[0] = (g[0] - n[0] * ng) * inv_len;
    out[1] = (g[1] - n[1] * ng) * inv_len;
    out[2] = (g[2] - n[2] * ng) * inv_len;
}

/* =========================================================================
 * 1. Vertex Gradient: Inertia + Gravity + Wind + Body Contact & Friction
 * ========================================================================= */
NEDO_EXPORT void nedo_vertex_grad(
    int N,
    const float *x,
    const float *inertial,
    const float *current,
    const float *mass,
    float dt,
    const float *gravity_vec,
    const float *wind_force, /* nullable */
    int num_colliders,
    const float *body_points,  /* (N, K, 3) nullable */
    const float *body_disp,    /* (N, K, 3) nullable */
    const float *body_normals, /* (N, K, 3) nullable */
    float body_radius,
    float body_stiffness,
    float friction,
    float friction_eps,
    float *out_grad
) {
    const float inv_dt2 = 1.0f / (dt * dt);
    const float gx = gravity_vec[0], gy = gravity_vec[1], gz = gravity_vec[2];
    const float eps = friction_eps * dt;
    const float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    const float k_over_r = body_stiffness / (body_radius > 1e-8f ? body_radius : 1e-8f);
    const int do_body = (num_colliders > 0 && body_points != NULL && body_stiffness > 0.0f);

    int i;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(N >= 512)
#endif
    for (i = 0; i < N; ++i) {
        float m = mass[i];
        float m_inv_dt2 = m * inv_dt2;
        const float *xi = x + i * 3;
        const float *ini = inertial + i * 3;
        float g0 = m_inv_dt2 * (xi[0] - ini[0]) - m * gx;
        float g1 = m_inv_dt2 * (xi[1] - ini[1]) - m * gy;
        float g2 = m_inv_dt2 * (xi[2] - ini[2]) - m * gz;

        if (wind_force) {
            g0 -= wind_force[i * 3 + 0];
            g1 -= wind_force[i * 3 + 1];
            g2 -= wind_force[i * 3 + 2];
        }

        if (do_body) {
            float eff_bk = m * 30000.0f;
            if (body_stiffness > eff_bk) eff_bk = body_stiffness;
            float k_over_r_v = eff_bk / (body_radius > 1e-8f ? body_radius : 1e-8f);
            const float *ci = current + i * 3;
            float dx_v = xi[0] - ci[0], dy_v = xi[1] - ci[1], dz_v = xi[2] - ci[2];
            for (int c = 0; c < num_colliders; ++c) {
                size_t idx = ((size_t)i * num_colliders + c) * 3;
                const float *pt = body_points + idx;
                const float *nm = body_normals + idx;
                float gap = (xi[0] - pt[0]) * nm[0] + (xi[1] - pt[1]) * nm[1] + (xi[2] - pt[2]) * nm[2];
                float pen = body_radius - gap;
                if (pen > 0.0f) {
                    float surf_load = k_over_r_v * body_radius * body_radius;
                    float load;
                    if (pen <= body_radius) {
                        load = k_over_r_v * pen * pen;
                    } else {
                        float over = pen - body_radius;
                        float max_over = 2.0f * body_radius;
                        float eff_over = max_over * tanhf(over / (max_over > 1e-6f ? max_over : 1e-6f));
                        load = surf_load + 2.0f * k_over_r_v * body_radius * eff_over;
                    }
                    g0 -= load * nm[0];
                    g1 -= load * nm[1];
                    g2 -= load * nm[2];

                    if (friction > 0.0f) {
                        const float *dp = body_disp + idx;
                        float rx = dx_v - dp[0], ry = dy_v - dp[1], rz = dz_v - dp[2];
                        float rn = rx * nm[0] + ry * nm[1] + rz * nm[2];
                        float tx = rx - rn * nm[0];
                        float ty = ry - rn * nm[1];
                        float tz = rz - rn * nm[2];
                        float dist = sqrtf(tx * tx + ty * ty + tz * tz);
                        if (dist > 1e-12f) {
                            float fl = friction * (load < surf_load ? load : surf_load);
                            float deriv = fl;
                            if (dist < eps) {
                                float r = dist * inv_eps;
                                deriv = fl * r * (2.0f - r);
                            }
                            float s = deriv / dist;
                            float fx = s * tx, fy = s * ty, fz = s * tz;
                            float fn = fx * nm[0] + fy * nm[1] + fz * nm[2];
                            g0 += fx - fn * nm[0];
                            g1 += fy - fn * nm[1];
                            g2 += fz - fn * nm[2];
                        }
                    }
                }
            }
        }

        out_grad[i * 3 + 0] = g0;
        out_grad[i * 3 + 1] = g1;
        out_grad[i * 3 + 2] = g2;
    }
}

/* =========================================================================
 * 2. Cloth 2D Neo-Hookean Stretching + Dihedral Bending Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_cloth_elasticity_grad(
    const float *x,
    int num_faces,
    const int32_t *faces,
    const float *dm_inv,
    const float *area,
    int num_hinges,
    const int32_t *hinges,
    const float *bending_weight,
    float mu,
    float bulk,
    float slope,
    float *grad
) {
    for (int f = 0; f < num_faces; ++f) {
        float ar = area[f];
        if (ar <= 0.0f) continue;

        int i0 = faces[f * 3 + 0];
        int i1 = faces[f * 3 + 1];
        int i2 = faces[f * 3 + 2];

        const float *x0 = x + i0 * 3;
        const float *x1 = x + i1 * 3;
        const float *x2 = x + i2 * 3;

        float a[3] = { x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2] };
        float b[3] = { x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2] };

        const float *dm = dm_inv + f * 4;
        float dm00 = dm[0], dm01 = dm[1], dm10 = dm[2], dm11 = dm[3];

        float f0[3] = {
            a[0] * dm00 + b[0] * dm10,
            a[1] * dm00 + b[1] * dm10,
            a[2] * dm00 + b[2] * dm10
        };
        float f1[3] = {
            a[0] * dm01 + b[0] * dm11,
            a[1] * dm01 + b[1] * dm11,
            a[2] * dm01 + b[2] * dm11
        };

        float cr[3];
        cross3(f0, f1, cr);
        float det = dot3(cr, cr);
        float ratio = sqrtf(det > 1e-20f ? det : 1e-20f);
        float deriv = (det < 1e-20f) ? slope : (bulk * (ratio - 1.0f) - mu) / (2.0f * ratio);
        float d2 = 2.0f * deriv;

        float f1xc[3], cxf0[3];
        cross3(f1, cr, f1xc);
        cross3(cr, f0, cxf0);

        float p0[3] = {
            ar * (mu * f0[0] + d2 * f1xc[0]),
            ar * (mu * f0[1] + d2 * f1xc[1]),
            ar * (mu * f0[2] + d2 * f1xc[2])
        };
        float p1[3] = {
            ar * (mu * f1[0] + d2 * cxf0[0]),
            ar * (mu * f1[1] + d2 * cxf0[1]),
            ar * (mu * f1[2] + d2 * cxf0[2])
        };

        float g1[3] = {
            p0[0] * dm00 + p1[0] * dm01,
            p0[1] * dm00 + p1[1] * dm01,
            p0[2] * dm00 + p1[2] * dm01
        };
        float g2[3] = {
            p0[0] * dm10 + p1[0] * dm11,
            p0[1] * dm10 + p1[1] * dm11,
            p0[2] * dm10 + p1[2] * dm11
        };

        float *gi0 = grad + i0 * 3;
        float *gi1 = grad + i1 * 3;
        float *gi2 = grad + i2 * 3;

        gi0[0] -= g1[0] + g2[0];
        gi0[1] -= g1[1] + g2[1];
        gi0[2] -= g1[2] + g2[2];

        gi1[0] += g1[0];
        gi1[1] += g1[1];
        gi1[2] += g1[2];

        gi2[0] += g2[0];
        gi2[1] += g2[1];
        gi2[2] += g2[2];
    }

    for (int h = 0; h < num_hinges; ++h) {
        float w = bending_weight[h];
        if (w <= 0.0f) continue;

        int h0 = hinges[h * 4 + 0];
        int h1 = hinges[h * 4 + 1];
        int h2 = hinges[h * 4 + 2];
        int h3 = hinges[h * 4 + 3];

        const float *x0 = x + h0 * 3;
        const float *x1 = x + h1 * 3;
        const float *x2 = x + h2 * 3;
        const float *x3 = x + h3 * 3;

        float a[3] = { x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2] };
        float b[3] = { x3[0] - x0[0], x3[1] - x0[1], x3[2] - x0[2] };
        float c[3] = { x3[0] - x1[0], x3[1] - x1[1], x3[2] - x1[2] };
        float d[3] = { x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2] };
        float edge[3] = { x3[0] - x2[0], x3[1] - x2[1], x3[2] - x2[2] };

        float first[3], second[3];
        cross3(a, b, first);
        cross3(c, d, second);

        float al = sqrtf(dot3(first, first));
        float bl = sqrtf(dot3(second, second));
        float el = sqrtf(dot3(edge, edge));
        float min_cross = el * fmaxf(8.e-5f, .01f * el);
        if (al < min_cross || bl < min_cross || el < 1e-6f) continue;

        float inv_al = 1.0f / al;
        float inv_bl = 1.0f / bl;
        float inv_el = 1.0f / el;

        float n1[3] = { first[0] * inv_al, first[1] * inv_al, first[2] * inv_al };
        float n2[3] = { second[0] * inv_bl, second[1] * inv_bl, second[2] * inv_bl };
        float tang[3] = { edge[0] * inv_el, edge[1] * inv_el, edge[2] * inv_el };

        float cr[3];
        cross3(n1, n2, cr);
        float cosine = dot3(n1, n2);
        float sine = dot3(tang, cr);
        float angle = atan2f(sine, cosine);

        float denom = cosine * cosine + sine * sine;
        if (denom < 1e-12f) denom = 1e-12f;
        float scale = w * angle / denom;
        float dc = -sine * scale;
        float ds = cosine * scale;

        float n2xt[3], txn1[3];
        cross3(n2, tang, n2xt);
        cross3(tang, n1, txn1);

        float v1[3] = { dc * n2[0] + ds * n2xt[0], dc * n2[1] + ds * n2xt[1], dc * n2[2] + ds * n2xt[2] };
        float v2[3] = { dc * n1[0] + ds * txn1[0], dc * n1[1] + ds * txn1[1], dc * n1[2] + ds * txn1[2] };
        float ve[3] = { ds * cr[0], ds * cr[1], ds * cr[2] };

        float g1[3], g2[3], ge[3];
        normal_deriv(n1, inv_al, v1, g1);
        normal_deriv(n2, inv_bl, v2, g2);
        normal_deriv(tang, inv_el, ve, ge);

        float ga[3], gb[3], gc[3], gd[3];
        cross3(b, g1, ga);
        cross3(g1, a, gb);
        cross3(d, g2, gc);
        cross3(g2, c, gd);

        float *gh0 = grad + h0 * 3;
        float *gh1 = grad + h1 * 3;
        float *gh2 = grad + h2 * 3;
        float *gh3 = grad + h3 * 3;

        for (int k = 0; k < 3; ++k) {
            gh0[k] += -ga[k] - gb[k];
            gh1[k] += -gc[k] - gd[k];
            gh2[k] += ga[k] + gd[k] - ge[k];
            gh3[k] += gb[k] + gc[k] + ge[k];
        }
    }
}

/* =========================================================================
 * 3. Volumetric 3D Stable Neo-Hookean Tetrahedral Elasticity Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_tet_elasticity_grad(
    const float *x,
    int num_tets,
    const int32_t *tets,
    const float *dm_inv,
    const float *volume,
    float mu,
    float lam,
    float *grad
) {
    float shift = 1.0f + mu / (lam > 1e-8f ? lam : 1e-8f);
    for (int t = 0; t < num_tets; ++t) {
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];

        const float *x0 = x + i0 * 3;
        const float *x1 = x + i1 * 3;
        const float *x2 = x + i2 * 3;
        const float *x3 = x + i3 * 3;

        float ds[3][3];
        for (int r = 0; r < 3; ++r) {
            ds[r][0] = x1[r] - x0[r];
            ds[r][1] = x2[r] - x0[r];
            ds[r][2] = x3[r] - x0[r];
        }

        const float *dm = dm_inv + t * 9;
        float f[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                f[r][c] = ds[r][0] * dm[0 * 3 + c] + ds[r][1] * dm[1 * 3 + c] + ds[r][2] * dm[2 * 3 + c];
            }
        }

        float f0[3] = { f[0][0], f[1][0], f[2][0] };
        float f1[3] = { f[0][1], f[1][1], f[2][1] };
        float f2[3] = { f[0][2], f[1][2], f[2][2] };
        float c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);

        float pressure = lam * (dot3(f0, c0) - shift);
        float vol = volume[t];

        float s[3][3];
        for (int r = 0; r < 3; ++r) {
            s[r][0] = vol * (mu * f0[r] + pressure * c0[r]);
            s[r][1] = vol * (mu * f1[r] + pressure * c1[r]);
            s[r][2] = vol * (mu * f2[r] + pressure * c2[r]);
        }

        float gj[3], gk[3], gl[3];
        for (int r = 0; r < 3; ++r) {
            gj[r] = s[r][0] * dm[0] + s[r][1] * dm[1] + s[r][2] * dm[2];
            gk[r] = s[r][0] * dm[3] + s[r][1] * dm[4] + s[r][2] * dm[5];
            gl[r] = s[r][0] * dm[6] + s[r][1] * dm[7] + s[r][2] * dm[8];
        }

        float *g0 = grad + i0 * 3;
        float *g1 = grad + i1 * 3;
        float *g2 = grad + i2 * 3;
        float *g3 = grad + i3 * 3;

        for (int r = 0; r < 3; ++r) {
            g0[r] -= gj[r] + gk[r] + gl[r];
            g1[r] += gj[r];
            g2[r] += gk[r];
            g3[r] += gl[r];
        }
    }
}

NEDO_EXPORT void nedo_cloth_elasticity_grad_per_face(
    const float *x,
    int num_faces,
    const int32_t *faces,
    const float *dm_inv,
    const float *area,
    const float *face_mat, /* (F, 3) [mu, bulk, slope] or [-warp, weft, shear] */
    int num_hinges,
    const int32_t *hinges,
    const float *bending_weight,
    float *grad
) {
    for (int f = 0; f < num_faces; ++f) {
        float ar = area[f];
        if (ar <= 0.0f) continue;
        float mu = face_mat[f * 3 + 0];
        float bulk = face_mat[f * 3 + 1];
        float slope = face_mat[f * 3 + 2];
        int i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
        const float *x0 = x + i0 * 3, *x1 = x + i1 * 3, *x2 = x + i2 * 3;
        float a[3] = { x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2] };
        float b[3] = { x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2] };
        const float *dm = dm_inv + f * 4;
        float dm00 = dm[0], dm01 = dm[1], dm10 = dm[2], dm11 = dm[3];
        float f0[3] = { a[0]*dm00 + b[0]*dm10, a[1]*dm00 + b[1]*dm10, a[2]*dm00 + b[2]*dm10 };
        float f1[3] = { a[0]*dm01 + b[0]*dm11, a[1]*dm01 + b[1]*dm11, a[2]*dm01 + b[2]*dm11 };
        float cr[3]; cross3(f0, f1, cr);
        float det = dot3(cr, cr);
        float ratio = sqrtf(det > 1e-20f ? det : 1e-20f);
        float k0 = mu, k1 = mu, d2;
        if (mu < 0.f) {
            /* CPU reference for k_cloth_elastic_grad, NeDO preset mu=12, bulk=36. */
            float warp = -mu, weft = bulk, shear = slope;
            float s = fminf(warp, weft);
            float u = fmaxf(sqrtf(dot3(f0, f0)), 1.e-7f);
            float v = fmaxf(sqrtf(dot3(f1, f1)), 1.e-7f);
            k0 = 12.f*s + (12.f*(shear-s)*v + 48.f*(warp-s)*(u-1.f))/u;
            k1 = 12.f*s + (12.f*(shear-s)*u + 48.f*(weft-s)*(v-1.f))/v;
            d2 = (36.f*s*(ratio-1.f) - 12.f*shear)/ratio;
        } else {
            d2 = det < 1e-20f ? 2.f*slope : (bulk*(ratio-1.f) - mu)/ratio;
        }
        float f1xc[3], cxf0[3]; cross3(f1, cr, f1xc); cross3(cr, f0, cxf0);
        float p0[3] = { ar*(k0*f0[0] + d2*f1xc[0]), ar*(k0*f0[1] + d2*f1xc[1]), ar*(k0*f0[2] + d2*f1xc[2]) };
        float p1[3] = { ar*(k1*f1[0] + d2*cxf0[0]), ar*(k1*f1[1] + d2*cxf0[1]), ar*(k1*f1[2] + d2*cxf0[2]) };
        float g1[3] = { p0[0]*dm00 + p1[0]*dm01, p0[1]*dm00 + p1[1]*dm01, p0[2]*dm00 + p1[2]*dm01 };
        float g2[3] = { p0[0]*dm10 + p1[0]*dm11, p0[1]*dm10 + p1[1]*dm11, p0[2]*dm10 + p1[2]*dm11 };
        float *gi0 = grad + i0 * 3, *gi1 = grad + i1 * 3, *gi2 = grad + i2 * 3;
        for (int k = 0; k < 3; ++k) { gi0[k] -= g1[k] + g2[k]; gi1[k] += g1[k]; gi2[k] += g2[k]; }
    }
    if (num_hinges > 0) {
        nedo_cloth_elasticity_grad(x, 0, NULL, NULL, NULL, num_hinges, hinges, bending_weight, 0.0f, 0.0f, 0.0f, grad);
    }
}

NEDO_EXPORT void nedo_tet_elasticity_grad_per_tet(
    const float *x,
    int num_tets,
    const int32_t *tets,
    const float *dm_inv,
    const float *volume,
    const float *tet_lame, /* (T, 2) [mu, lam] */
    float *grad
) {
    for (int t = 0; t < num_tets; ++t) {
        float mu = tet_lame[t * 2 + 0];
        float lam = tet_lame[t * 2 + 1];
        float shift = 1.0f + mu / (lam > 1e-8f ? lam : 1e-8f);
        int i0 = tets[t * 4 + 0], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
        const float *x0 = x + i0 * 3, *x1 = x + i1 * 3, *x2 = x + i2 * 3, *x3 = x + i3 * 3;
        float ds[3][3];
        for (int r = 0; r < 3; ++r) { ds[r][0] = x1[r] - x0[r]; ds[r][1] = x2[r] - x0[r]; ds[r][2] = x3[r] - x0[r]; }
        const float *dm = dm_inv + t * 9;
        float f[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                f[r][c] = ds[r][0] * dm[0 * 3 + c] + ds[r][1] * dm[1 * 3 + c] + ds[r][2] * dm[2 * 3 + c];
        float f0[3] = { f[0][0], f[1][0], f[2][0] };
        float f1[3] = { f[0][1], f[1][1], f[2][1] };
        float f2[3] = { f[0][2], f[1][2], f[2][2] };
        float c0[3], c1[3], c2[3];
        cross3(f1, f2, c0); cross3(f2, f0, c1); cross3(f0, f1, c2);
        float pressure = lam * (dot3(f0, c0) - shift), vol = volume[t];
        float s[3][3];
        for (int r = 0; r < 3; ++r) {
            s[r][0] = vol * (mu * f0[r] + pressure * c0[r]);
            s[r][1] = vol * (mu * f1[r] + pressure * c1[r]);
            s[r][2] = vol * (mu * f2[r] + pressure * c2[r]);
        }
        float gj[3], gk[3], gl[3];
        for (int r = 0; r < 3; ++r) {
            gj[r] = s[r][0] * dm[0] + s[r][1] * dm[1] + s[r][2] * dm[2];
            gk[r] = s[r][0] * dm[3] + s[r][1] * dm[4] + s[r][2] * dm[5];
            gl[r] = s[r][0] * dm[6] + s[r][1] * dm[7] + s[r][2] * dm[8];
        }
        float *g0 = grad + i0 * 3, *g1 = grad + i1 * 3, *g2 = grad + i2 * 3, *g3 = grad + i3 * 3;
        for (int r = 0; r < 3; ++r) { g0[r] -= gj[r] + gk[r] + gl[r]; g1[r] += gj[r]; g2[r] += gk[r]; g3[r] += gl[r]; }
    }
}

NEDO_EXPORT void nedo_stitch_grad(
    const float *x,
    int num_stitches,
    const int32_t *stitch_indices,
    const float *stitch_ratios,
    float stiffness,
    float *grad
) {
    if (num_stitches <= 0 || stiffness <= 0.0f) return;
    for (int s = 0; s < num_stitches; ++s) {
        int i = stitch_indices[s * 3 + 0];
        int j = stitch_indices[s * 3 + 1];
        int k = stitch_indices[s * 3 + 2];
        float r = stitch_ratios[s];
        float local_stiffness = stiffness;
        if (j == k && r < 0.f) { local_stiffness *= -r; r = 0.f; }
        float one_m_r = 1.0f - r;
        const float *xi = x + i * 3, *xj = x + j * 3, *xk = x + k * 3;
        float *gi = grad + i * 3, *gj = grad + j * 3, *gk = grad + k * 3;
        for (int c = 0; c < 3; ++c) {
            float gap = (xi[c] - xj[c]) - r * (xk[c] - xj[c]);
            float f = local_stiffness * gap;
            gi[c] += f;
            gj[c] -= one_m_r * f;
            gk[c] -= r * f;
        }
    }
}

NEDO_EXPORT void nedo_wind_force(
    int N,
    const float *x,
    int num_faces,
    const int32_t *faces,
    const float *wind_dir,
    float wind_strength,
    float *out_force
) {
    memset(out_force, 0, (size_t)N * 3 * sizeof(float));
    if (num_faces <= 0 || wind_strength == 0.0f) return;
    float wx = wind_dir[0], wy = wind_dir[1], wz = wind_dir[2];
    if (wx * wx + wy * wy + wz * wz < 1e-10f) return;
    const float coeff = wind_strength * (0.5f / 3.0f);
    for (int f = 0; f < num_faces; ++f) {
        int i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
        const float *p0 = x + i0 * 3, *p1 = x + i1 * 3, *p2 = x + i2 * 3;
        float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
        float e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
        float n[3];
        cross3(e1, e2, n);
        float n_len = sqrtf(dot3(n, n));
        float denom = n_len > 1e-8f ? n_len : 1e-8f;
        float inv_len = 1.0f / denom;
        float nh0 = n[0] * inv_len, nh1 = n[1] * inv_len, nh2 = n[2] * inv_len;
        float proj = nh0 * wx + nh1 * wy + nh2 * wz;
        float scale = coeff * denom * proj;
        float fx = scale * nh0, fy = scale * nh1, fz = scale * nh2;
        out_force[i0 * 3 + 0] += fx; out_force[i0 * 3 + 1] += fy; out_force[i0 * 3 + 2] += fz;
        out_force[i1 * 3 + 0] += fx; out_force[i1 * 3 + 1] += fy; out_force[i1 * 3 + 2] += fz;
        out_force[i2 * 3 + 0] += fx; out_force[i2 * 3 + 1] += fy; out_force[i2 * 3 + 2] += fz;
    }
}

/* =========================================================================
 * 4. C99 Spatial-Hash Broad-Phase + VT/EE Contact Gradient + DAT Projection
 * ========================================================================= */
static inline uint32_t hash_cell(int cx, int cy, int cz, uint32_t mask) {
    uint32_t h = (uint32_t)cx * 73856093u ^ (uint32_t)cy * 19349663u ^ (uint32_t)cz * 83492791u;
    return h & mask;
}

static inline int binary_search_i64(const int64_t *arr, int n, int64_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int64_t v = arr[mid];
        if (v == key) return 1;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

static inline void tri_closest_point(
    const float a[3], const float b[3], const float c[3], const float p[3],
    float closest[3], float bary[3]
) {
    float ab[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float ac[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float ap[3] = { p[0] - a[0], p[1] - a[1], p[2] - a[2] };
    float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        closest[0] = a[0]; closest[1] = a[1]; closest[2] = a[2];
        bary[0] = 1.0f; bary[1] = 0.0f; bary[2] = 0.0f;
        return;
    }
    float bp[3] = { p[0] - b[0], p[1] - b[1], p[2] - b[2] };
    float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        closest[0] = b[0]; closest[1] = b[1]; closest[2] = b[2];
        bary[0] = 0.0f; bary[1] = 1.0f; bary[2] = 0.0f;
        return;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3 > 1e-12f ? d1 - d3 : 1e-12f);
        closest[0] = a[0] + v * ab[0]; closest[1] = a[1] + v * ab[1]; closest[2] = a[2] + v * ab[2];
        bary[0] = 1.0f - v; bary[1] = v; bary[2] = 0.0f;
        return;
    }
    float cp[3] = { p[0] - c[0], p[1] - c[1], p[2] - c[2] };
    float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        closest[0] = c[0]; closest[1] = c[1]; closest[2] = c[2];
        bary[0] = 0.0f; bary[1] = 0.0f; bary[2] = 1.0f;
        return;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6 > 1e-12f ? d2 - d6 : 1e-12f);
        closest[0] = a[0] + w * ac[0]; closest[1] = a[1] + w * ac[1]; closest[2] = a[2] + w * ac[2];
        bary[0] = 1.0f - w; bary[1] = 0.0f; bary[2] = w;
        return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float denom = (d4 - d3) + (d5 - d6);
        float w = (d4 - d3) / (denom > 1e-12f ? denom : 1e-12f);
        closest[0] = b[0] + w * (c[0] - b[0]);
        closest[1] = b[1] + w * (c[1] - b[1]);
        closest[2] = b[2] + w * (c[2] - b[2]);
        bary[0] = 0.0f; bary[1] = 1.0f - w; bary[2] = w;
        return;
    }
    float denom = va + vb + vc;
    float inv_d = 1.0f / (denom > 1e-12f ? denom : 1e-12f);
    float v = vb * inv_d, w = vc * inv_d, u = 1.0f - v - w;
    closest[0] = u * a[0] + v * b[0] + w * c[0];
    closest[1] = u * a[1] + v * b[1] + w * c[1];
    closest[2] = u * a[2] + v * b[2] + w * c[2];
    bary[0] = u; bary[1] = v; bary[2] = w;
}

static inline void edge_edge_closest_st(
    const float a0[3], const float a1[3], const float b0[3], const float b1[3],
    float eps, float *out_s, float *out_t
) {
    float d1[3] = { a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2] };
    float d2[3] = { b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2] };
    float r[3]  = { a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2] };
    float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r), c = dot3(d1, r), b = dot3(d1, d2);
    float denom = a * e - b * b;
    float s = (denom > eps) ? clampf((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
    float t = (b * s + f) / (e > 1e-12f ? e : 1e-12f);
    if (t < 0.0f) {
        t = 0.0f;
        s = clampf(-c / (a > 1e-12f ? a : 1e-12f), 0.0f, 1.0f);
    } else if (t > 1.0f) {
        t = 1.0f;
        s = clampf((b - c) / (a > 1e-12f ? a : 1e-12f), 0.0f, 1.0f);
    }
    *out_s = s;
    *out_t = t;
}

static void detect_self_contacts_impl(
    int num_verts,
    const float *pos,
    int num_faces,
    const int32_t *faces,
    int num_edges,
    const int32_t *edges,
    int num_vt_filter,
    const int64_t *vt_filter,
    int num_ee_filter,
    const int64_t *ee_filter,
    const int32_t *no_self_body,
    float query_radius,
    int max_pairs,
    int32_t *out_vt_v,
    int32_t *out_vt_f,
    int32_t *out_ee_a,
    int32_t *out_ee_b,
    int32_t *out_counts /* [vt_count, ee_count] */
) {
    out_counts[0] = 0;
    out_counts[1] = 0;
    if (num_faces <= 0 || query_radius <= 0.0f) return;

    float max_e2 = 0.0f;
    for (int e = 0; e < num_edges; ++e) {
        const float *p0 = pos + (size_t)edges[e * 2 + 0] * 3;
        const float *p1 = pos + (size_t)edges[e * 2 + 1] * 3;
        float dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_e2) max_e2 = d2;
    }
    float max_edge = sqrtf(max_e2);
    float det_r = query_radius + 2.0e-6f;
    float cell_size = det_r * 1.5f;
    if (max_edge > cell_size) cell_size = max_edge;
    if (cell_size < 1e-4f) cell_size = 1e-4f;
    float inv_cell = 1.0f / cell_size;
    float ee_pad = det_r + 0.5f * max_edge;

    /* Power-of-two hash table size >= 2 * num_verts */
    uint32_t table_sz = 1024u;
    while (table_sz < (uint32_t)(num_verts * 2 + 16) && table_sz < (1u << 20)) table_sz <<= 1;
    uint32_t mask = table_sz - 1u;

    int32_t *head = (int32_t *)malloc((size_t)table_sz * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc((size_t)num_verts * sizeof(int32_t));
    int32_t *v_cx = (int32_t *)malloc((size_t)num_verts * 3 * sizeof(int32_t));
    uint8_t *surf_mask = (uint8_t *)calloc((size_t)(num_verts > 0 ? num_verts : 1), 1);
    if (!head || !next || !v_cx || !surf_mask) {
        free(head); free(next); free(v_cx); free(surf_mask);
        return;
    }
    memset(head, -1, (size_t)table_sz * sizeof(int32_t));
    for (int f = 0; f < num_faces * 3; ++f) {
        int vi = faces[f];
        if (vi >= 0 && vi < num_verts) surf_mask[vi] = 1;
    }

    for (int v = 0; v < num_verts; ++v) {
        if (!surf_mask[v]) continue;
        int cx = (int)floorf(pos[v * 3 + 0] * inv_cell);
        int cy = (int)floorf(pos[v * 3 + 1] * inv_cell);
        int cz = (int)floorf(pos[v * 3 + 2] * inv_cell);
        v_cx[v * 3 + 0] = cx;
        v_cx[v * 3 + 1] = cy;
        v_cx[v * 3 + 2] = cz;
        uint32_t h = hash_cell(cx, cy, cz, mask);
        next[v] = head[h];
        head[h] = v;
    }

    /* VT candidates */
    int vt_n = 0;
    float r2_pad = det_r * det_r;
    for (int f = 0; f < num_faces && vt_n < max_pairs; ++f) {
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        int bf = no_self_body ? no_self_body[f0] : 0;
        const float *p0 = pos + f0 * 3;
        const float *p1 = pos + f1 * 3;
        const float *p2 = pos + f2 * 3;
        float mn_f[3], mx_f[3], lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            float mn = p0[k] < p1[k] ? p0[k] : p1[k];
            if (p2[k] < mn) mn = p2[k];
            float mx = p0[k] > p1[k] ? p0[k] : p1[k];
            if (p2[k] > mx) mx = p2[k];
            mn_f[k] = mn; mx_f[k] = mx;
            lo[k] = mn - det_r;
            hi[k] = mx + det_r;
        }
        int lx = (int)floorf(lo[0] * inv_cell), hx = (int)floorf(hi[0] * inv_cell);
        int ly = (int)floorf(lo[1] * inv_cell), hy = (int)floorf(hi[1] * inv_cell);
        int lz = (int)floorf(lo[2] * inv_cell), hz = (int)floorf(hi[2] * inv_cell);

        for (int cx = lx; cx <= hx && vt_n < max_pairs; ++cx) {
            for (int cy = ly; cy <= hy && vt_n < max_pairs; ++cy) {
                for (int cz = lz; cz <= hz && vt_n < max_pairs; ++cz) {
                    uint32_t h = hash_cell(cx, cy, cz, mask);
                    for (int v = head[h]; v >= 0 && vt_n < max_pairs; v = next[v]) {
                        if (v == f0 || v == f1 || v == f2) continue;
                        if (bf > 0 && no_self_body[v] == bf) continue;
                        if (v_cx[v * 3 + 0] != cx || v_cx[v * 3 + 1] != cy || v_cx[v * 3 + 2] != cz) continue;
                        const float *pv = pos + v * 3;
                        /* Tight AABB distance check */
                        float d2 = 0.0f;
                        for (int k = 0; k < 3; ++k) {
                            float g = 0.0f;
                            if (pv[k] < mn_f[k]) g = mn_f[k] - pv[k];
                            else if (pv[k] > mx_f[k]) g = pv[k] - mx_f[k];
                            d2 += g * g;
                        }
                        if (d2 > r2_pad) continue;
                        if (num_vt_filter > 0) {
                            int64_t key = (int64_t)v * (int64_t)num_faces + (int64_t)f;
                            if (binary_search_i64(vt_filter, num_vt_filter, key)) continue;
                        }
                        float cl[3], bary[3];
                        tri_closest_point(p0, p1, p2, pv, cl, bary);
                        float dx = pv[0] - cl[0], dy = pv[1] - cl[1], dz = pv[2] - cl[2];
                        if (dx * dx + dy * dy + dz * dz > r2_pad) continue;
                        out_vt_v[vt_n] = v;
                        out_vt_f[vt_n] = f;
                        vt_n++;
                    }
                }
            }
        }
    }
    out_counts[0] = vt_n;

    /* EE candidates via edge midpoint spatial hash */
    uint32_t etable_sz = 1024u;
    while (etable_sz < (uint32_t)(num_edges * 2 + 16) && etable_sz < (1u << 20)) etable_sz <<= 1;
    uint32_t emask = etable_sz - 1u;
    int32_t *ehead = (int32_t *)malloc((size_t)etable_sz * sizeof(int32_t));
    int32_t *enext = (int32_t *)malloc((size_t)num_edges * sizeof(int32_t));
    int32_t *e_cx  = (int32_t *)malloc((size_t)num_edges * 3 * sizeof(int32_t));
    if (ehead && enext && e_cx) {
        memset(ehead, -1, (size_t)etable_sz * sizeof(int32_t));
        for (int e = 0; e < num_edges; ++e) {
            const float *p0 = pos + edges[e * 2 + 0] * 3;
            const float *p1 = pos + edges[e * 2 + 1] * 3;
            int cx = (int)floorf(0.5f * (p0[0] + p1[0]) * inv_cell);
            int cy = (int)floorf(0.5f * (p0[1] + p1[1]) * inv_cell);
            int cz = (int)floorf(0.5f * (p0[2] + p1[2]) * inv_cell);
            e_cx[e * 3 + 0] = cx; e_cx[e * 3 + 1] = cy; e_cx[e * 3 + 2] = cz;
            uint32_t h = hash_cell(cx, cy, cz, emask);
            enext[e] = ehead[h];
            ehead[h] = e;
        }
        int ee_n = 0;
        for (int e = 0; e < num_edges && ee_n < max_pairs; ++e) {
            int i0 = edges[e * 2 + 0], i1 = edges[e * 2 + 1];
            int be = no_self_body ? no_self_body[i0] : 0;
            const float *a0 = pos + i0 * 3;
            const float *a1 = pos + i1 * 3;
            float lo0[3], hi0[3], mn0_v[3], mx0_v[3];
            for (int k = 0; k < 3; ++k) {
                mn0_v[k] = a0[k] < a1[k] ? a0[k] : a1[k];
                mx0_v[k] = a0[k] > a1[k] ? a0[k] : a1[k];
                lo0[k] = mn0_v[k] - ee_pad;
                hi0[k] = mx0_v[k] + ee_pad;
            }
            int lx = (int)floorf(lo0[0] * inv_cell), hx = (int)floorf(hi0[0] * inv_cell);
            int ly = (int)floorf(lo0[1] * inv_cell), hy = (int)floorf(hi0[1] * inv_cell);
            int lz = (int)floorf(lo0[2] * inv_cell), hz = (int)floorf(hi0[2] * inv_cell);

            for (int cx = lx; cx <= hx && ee_n < max_pairs; ++cx) {
                for (int cy = ly; cy <= hy && ee_n < max_pairs; ++cy) {
                    for (int cz = lz; cz <= hz && ee_n < max_pairs; ++cz) {
                        uint32_t h = hash_cell(cx, cy, cz, emask);
                        for (int o = ehead[h]; o >= 0 && ee_n < max_pairs; o = enext[o]) {
                            if (o <= e) continue;
                            if (e_cx[o * 3 + 0] != cx || e_cx[o * 3 + 1] != cy || e_cx[o * 3 + 2] != cz) continue;
                            int j0 = edges[o * 2 + 0], j1 = edges[o * 2 + 1];
                            if (i0 == j0 || i0 == j1 || i1 == j0 || i1 == j1) continue;
                            if (be > 0 && no_self_body[j0] == be) continue;
                            const float *b0 = pos + j0 * 3;
                            const float *b1 = pos + j1 * 3;
                            float d2 = 0.0f;
                            for (int k = 0; k < 3; ++k) {
                                float mn0 = mn0_v[k], mx0 = mx0_v[k];
                                float mn1 = b0[k] < b1[k] ? b0[k] : b1[k];
                                float mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
                                float g = 0.0f;
                                if (mn0 > mx1) g = mn0 - mx1;
                                else if (mn1 > mx0) g = mn1 - mx0;
                                d2 += g * g;
                            }
                            if (d2 > r2_pad) continue;
                            if (num_ee_filter > 0) {
                                int64_t key = (int64_t)e * (int64_t)num_edges + (int64_t)o;
                                if (binary_search_i64(ee_filter, num_ee_filter, key)) continue;
                            }
                            float es, et;
                            edge_edge_closest_st(a0, a1, b0, b1, 1e-10f, &es, &et);
                            float dx = (a0[0] + es * (a1[0] - a0[0])) - (b0[0] + et * (b1[0] - b0[0]));
                            float dy = (a0[1] + es * (a1[1] - a0[1])) - (b0[1] + et * (b1[1] - b0[1]));
                            float dz = (a0[2] + es * (a1[2] - a0[2])) - (b0[2] + et * (b1[2] - b0[2]));
                            if (dx * dx + dy * dy + dz * dz > r2_pad) continue;
                            out_ee_a[ee_n] = e;
                            out_ee_b[ee_n] = o;
                            ee_n++;
                        }
                    }
                }
            }
        }
        out_counts[1] = ee_n;
    }
    free(ehead); free(enext); free(e_cx);
    free(head); free(next); free(v_cx); free(surf_mask);
}

NEDO_EXPORT void nedo_detect_self_contacts(
    int num_verts,
    const float *pos,
    int num_faces,
    const int32_t *faces,
    int num_edges,
    const int32_t *edges,
    int num_vt_filter,
    const int64_t *vt_filter,
    int num_ee_filter,
    const int64_t *ee_filter,
    float query_radius,
    int max_pairs,
    int32_t *out_vt_v,
    int32_t *out_vt_f,
    int32_t *out_ee_a,
    int32_t *out_ee_b,
    int32_t *out_counts /* [vt_count, ee_count] */
) {
    detect_self_contacts_impl(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        NULL, query_radius, max_pairs,
        out_vt_v, out_vt_f, out_ee_a, out_ee_b, out_counts
    );
}

NEDO_EXPORT void nedo_detect_self_contacts_v2(
    int num_verts,
    const float *pos,
    int num_faces,
    const int32_t *faces,
    int num_edges,
    const int32_t *edges,
    int num_vt_filter,
    const int64_t *vt_filter,
    int num_ee_filter,
    const int64_t *ee_filter,
    const int32_t *no_self_body,
    float query_radius,
    int max_pairs,
    int32_t *out_vt_v,
    int32_t *out_vt_f,
    int32_t *out_ee_a,
    int32_t *out_ee_b,
    int32_t *out_counts /* [vt_count, ee_count] */
) {
    detect_self_contacts_impl(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        no_self_body, query_radius, max_pairs,
        out_vt_v, out_vt_f, out_ee_a, out_ee_b, out_counts
    );
}

static inline void scatter_contact_force_mass(
    const float sep[3], const int ids[4], const float w[4],
    const float *x, const float *current, float m_eff, float inv_dt2,
    float radius, float sc_stiffness, float friction, float eps, float inv_eps,
    float *grad
) {
    float dist = sqrtf(dot3(sep, sep));
    if (dist <= 1e-9f || dist >= radius) return;
    float inv_d = 1.0f / dist;
    float n[3] = { sep[0] * inv_d, sep[1] * inv_d, sep[2] * inv_d };
    float pen = radius - dist;
    float eff_k = m_eff * 30000.0f;
    if (sc_stiffness > eff_k) eff_k = sc_stiffness;
    float raw_load = (eff_k / (radius > 1e-8f ? radius : 1e-8f)) * pen * pen;
    float max_load = 200.0f * m_eff * inv_dt2 * radius;
    if (max_load < 1e-5f) max_load = 1e-5f;
    float load = max_load * tanhf(raw_load / max_load);

    float rel[3] = { 0.0f, 0.0f, 0.0f };
    for (int c = 0; c < 4; ++c) {
        const float *xc = x + ids[c] * 3;
        const float *cc = current + ids[c] * 3;
        rel[0] += w[c] * (xc[0] - cc[0]);
        rel[1] += w[c] * (xc[1] - cc[1]);
        rel[2] += w[c] * (xc[2] - cc[2]);
    }
    float rn = dot3(rel, n);
    float damp_fac = clampf(0.45f * (rn / (radius > 1e-4f ? radius : 1e-4f)), -0.35f, 0.85f);
    float eff_load = load * (1.0f - damp_fac);
    float force[3] = { -eff_load * n[0], -eff_load * n[1], -eff_load * n[2] };

    if (friction > 0.0f) {
        float tang[3] = { rel[0] - rn * n[0], rel[1] - rn * n[1], rel[2] - rn * n[2] };
        float td = sqrtf(dot3(tang, tang));
        if (td > 1e-12f) {
            float fl = friction * load;
            float deriv = fl;
            if (td < eps) {
                float r = td * inv_eps;
                deriv = fl * r * (2.0f - r);
            }
            float s = deriv / td;
            float fg[3] = { s * tang[0], s * tang[1], s * tang[2] };
            float fn = dot3(fg, n);
            force[0] += fg[0] - fn * n[0];
            force[1] += fg[1] - fn * n[1];
            force[2] += fg[2] - fn * n[2];
        }
    }

    for (int c = 0; c < 4; ++c) {
        float *gc = grad + ids[c] * 3;
        gc[0] += w[c] * force[0];
        gc[1] += w[c] * force[1];
        gc[2] += w[c] * force[2];
    }
}

NEDO_EXPORT void nedo_cloth_contact_grad_v2(
    const float *x,
    const float *current,
    const float *mass,
    const int32_t *faces,
    const int32_t *edges,
    int vt_count,
    const int32_t *vt_v,
    const int32_t *vt_f,
    int ee_count,
    const int32_t *ee_a,
    const int32_t *ee_b,
    float radius,
    float stiffness,
    float friction,
    float friction_eps,
    float dt,
    float edge_eps,
    float *grad
) {
    if (stiffness <= 0.0f || radius <= 0.0f) return;
    float eps = friction_eps * dt;
    float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    float inv_dt2 = 1.0f / (dt * dt > 1e-12f ? dt * dt : 1e-12f);
    float r2 = radius * radius;

    for (int p = 0; p < vt_count; ++p) {
        int v = vt_v[p], f = vt_f[p];
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        const float *pv = x + v * 3;
        const float *a = x + f0 * 3, *b = x + f1 * 3, *c = x + f2 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn = a[k] < b[k] ? a[k] : b[k]; if (c[k] < mn) mn = c[k];
            float mx = a[k] > b[k] ? a[k] : b[k]; if (c[k] > mx) mx = c[k];
            float g = pv[k] < mn ? (mn - pv[k]) : (pv[k] > mx ? (pv[k] - mx) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float cl[3], bary[3];
        tri_closest_point(a, b, c, pv, cl, bary);
        float sep[3] = { pv[0] - cl[0], pv[1] - cl[1], pv[2] - cl[2] };
        int ids[4] = { v, f0, f1, f2 };
        float w[4] = { 1.0f, -bary[0], -bary[1], -bary[2] };
        float mf = (mass[f0] + mass[f1] + mass[f2]) * 0.3333333f;
        float m_eff = mass[v] < mf ? mass[v] : mf;
        scatter_contact_force_mass(sep, ids, w, x, current, m_eff, inv_dt2, radius, stiffness, friction, eps, inv_eps, grad);
    }

    for (int p = 0; p < ee_count; ++p) {
        int ea = ee_a[p], eb = ee_b[p];
        int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
        const float *a0 = x + i0 * 3, *a1 = x + i1 * 3, *b0 = x + j0 * 3, *b1 = x + j1 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn0 = a0[k] < a1[k] ? a0[k] : a1[k], mx0 = a0[k] > a1[k] ? a0[k] : a1[k];
            float mn1 = b0[k] < b1[k] ? b0[k] : b1[k], mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
            float g = mn0 > mx1 ? (mn0 - mx1) : (mn1 > mx0 ? (mn1 - mx0) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float es, et;
        edge_edge_closest_st(a0, a1, b0, b1, edge_eps, &es, &et);
        float sep[3] = {
            (a0[0] + es * (a1[0] - a0[0])) - (b0[0] + et * (b1[0] - b0[0])),
            (a0[1] + es * (a1[1] - a0[1])) - (b0[1] + et * (b1[1] - b0[1])),
            (a0[2] + es * (a1[2] - a0[2])) - (b0[2] + et * (b1[2] - b0[2])),
        };
        int ids[4] = { i0, i1, j0, j1 };
        float w[4] = { 1.0f - es, es, et - 1.0f, -et };
        float ma = mass[i0] + mass[i1], mb = mass[j0] + mass[j1];
        float m_eff = 0.5f * (ma < mb ? ma : mb);
        scatter_contact_force_mass(sep, ids, w, x, current, m_eff, inv_dt2, radius, stiffness, friction, eps, inv_eps, grad);
    }
}

static inline void scatter_contact_force(
    const float sep[3], const int ids[4], const float w[4],
    const float *x, const float *current,
    float radius, float k_over_r, float friction, float eps, float inv_eps,
    float *grad
) {
    float dist = sqrtf(dot3(sep, sep));
    if (dist <= 1e-9f || dist >= radius) return;
    float inv_d = 1.0f / dist;
    float n[3] = { sep[0] * inv_d, sep[1] * inv_d, sep[2] * inv_d };
    float pen = radius - dist;
    float raw_load = k_over_r * pen * pen;
    float max_load = 4.0f;
    float load = max_load * tanhf(raw_load / max_load);

    float rel[3] = { 0.0f, 0.0f, 0.0f };
    for (int c = 0; c < 4; ++c) {
        const float *xc = x + ids[c] * 3;
        const float *cc = current + ids[c] * 3;
        rel[0] += w[c] * (xc[0] - cc[0]);
        rel[1] += w[c] * (xc[1] - cc[1]);
        rel[2] += w[c] * (xc[2] - cc[2]);
    }
    float rn = dot3(rel, n);
    float damp_fac = clampf(0.45f * (rn / (radius > 1e-4f ? radius : 1e-4f)), -0.35f, 0.85f);
    float eff_load = load * (1.0f - damp_fac);
    float force[3] = { -eff_load * n[0], -eff_load * n[1], -eff_load * n[2] };

    if (friction > 0.0f) {
        float tang[3] = { rel[0] - rn * n[0], rel[1] - rn * n[1], rel[2] - rn * n[2] };
        float td = sqrtf(dot3(tang, tang));
        if (td > 1e-12f) {
            float fl = friction * load;
            float deriv = fl;
            if (td < eps) {
                float r = td * inv_eps;
                deriv = fl * r * (2.0f - r);
            }
            float s = deriv / td;
            float fg[3] = { s * tang[0], s * tang[1], s * tang[2] };
            float fn = dot3(fg, n);
            force[0] += fg[0] - fn * n[0];
            force[1] += fg[1] - fn * n[1];
            force[2] += fg[2] - fn * n[2];
        }
    }

    for (int c = 0; c < 4; ++c) {
        float *gc = grad + ids[c] * 3;
        gc[0] += w[c] * force[0];
        gc[1] += w[c] * force[1];
        gc[2] += w[c] * force[2];
    }
}

NEDO_EXPORT void nedo_cloth_contact_grad(
    const float *x,
    const float *current,
    const int32_t *faces,
    const int32_t *edges,
    int vt_count,
    const int32_t *vt_v,
    const int32_t *vt_f,
    int ee_count,
    const int32_t *ee_a,
    const int32_t *ee_b,
    float radius,
    float stiffness,
    float friction,
    float friction_eps,
    float dt,
    float edge_eps,
    float *grad
) {
    if (stiffness <= 0.0f || radius <= 0.0f) return;
    float eps = friction_eps * dt;
    float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    float k_over_r = stiffness / (radius > 1e-8f ? radius : 1e-8f);
    float r2 = radius * radius;

    for (int p = 0; p < vt_count; ++p) {
        int v = vt_v[p], f = vt_f[p];
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        const float *pv = x + v * 3;
        const float *a = x + f0 * 3, *b = x + f1 * 3, *c = x + f2 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn = a[k] < b[k] ? a[k] : b[k]; if (c[k] < mn) mn = c[k];
            float mx = a[k] > b[k] ? a[k] : b[k]; if (c[k] > mx) mx = c[k];
            float g = pv[k] < mn ? (mn - pv[k]) : (pv[k] > mx ? (pv[k] - mx) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float cl[3], bary[3];
        tri_closest_point(a, b, c, pv, cl, bary);
        float sep[3] = { pv[0] - cl[0], pv[1] - cl[1], pv[2] - cl[2] };
        int ids[4] = { v, f0, f1, f2 };
        float w[4] = { 1.0f, -bary[0], -bary[1], -bary[2] };
        scatter_contact_force(sep, ids, w, x, current, radius, k_over_r, friction, eps, inv_eps, grad);
    }

    for (int p = 0; p < ee_count; ++p) {
        int ea = ee_a[p], eb = ee_b[p];
        int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
        const float *a0 = x + i0 * 3, *a1 = x + i1 * 3, *b0 = x + j0 * 3, *b1 = x + j1 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn0 = a0[k] < a1[k] ? a0[k] : a1[k], mx0 = a0[k] > a1[k] ? a0[k] : a1[k];
            float mn1 = b0[k] < b1[k] ? b0[k] : b1[k], mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
            float g = mn0 > mx1 ? (mn0 - mx1) : (mn1 > mx0 ? (mn1 - mx0) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float s, t;
        edge_edge_closest_st(a0, a1, b0, b1, edge_eps, &s, &t);
        float sep[3] = {
            (a0[0] + s * (a1[0] - a0[0])) - (b0[0] + t * (b1[0] - b0[0])),
            (a0[1] + s * (a1[1] - a0[1])) - (b0[1] + t * (b1[1] - b0[1])),
            (a0[2] + s * (a1[2] - a0[2])) - (b0[2] + t * (b1[2] - b0[2]))
        };
        int ids[4] = { i0, i1, j0, j1 };
        float w[4] = { 1.0f - s, s, t - 1.0f, -t };
        scatter_contact_force(sep, ids, w, x, current, radius, k_over_r, friction, eps, inv_eps, grad);
    }
}

typedef struct { float n[3]; float sup[3]; float gap; } CpuDatPlane;

static inline float cpu_dat_reps(float scale) {
    float s = 4.76837158203125e-7f * scale;
    return s > 1e-6f ? s : 1e-6f;
}

static inline void cpu_feature_cross(const float a[3], const float b[3], float out[3]) {
    float aa = dot3(a, a), bb = dot3(b, b);
    if (aa <= 1e-18f || bb <= 1e-18f) { out[0] = out[1] = out[2] = 0.0f; return; }
    float c[3]; cross3(a, b, c);
    float cc = dot3(c, c);
    if (cc <= 1e-8f * aa * bb) { out[0] = out[1] = out[2] = 0.0f; return; }
    float inv = 1.0f / sqrtf(cc);
    out[0] = c[0] * inv; out[1] = c[1] * inv; out[2] = c[2] * inv;
}

static inline void cpu_seg_pt(const float p[3], const float a[3], const float b[3], float out[3]) {
    float d[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
    float nn = dot3(d, d);
    if (nn <= 1e-18f) { out[0]=a[0]; out[1]=a[1]; out[2]=a[2]; return; }
    float pa[3] = { p[0]-a[0], p[1]-a[1], p[2]-a[2] };
    float pb[3] = { p[0]-b[0], p[1]-b[1], p[2]-b[2] };
    if (dot3(pa, pa) <= dot3(pb, pb)) {
        float t = clampf(dot3(pa, d) / nn, 0.0f, 1.0f);
        out[0]=a[0]+t*d[0]; out[1]=a[1]+t*d[1]; out[2]=a[2]+t*d[2];
    } else {
        float t = clampf((-dot3(pb, d)) / nn, 0.0f, 1.0f);
        out[0]=b[0]-t*d[0]; out[1]=b[1]-t*d[1]; out[2]=b[2]-t*d[2];
    }
}

static inline CpuDatPlane cpu_dat_certify(const float axis[3], const float p[4][3], int split) {
    CpuDatPlane best;
    best.n[0]=best.n[1]=best.n[2]=0.0f;
    best.sup[0]=p[split][0]; best.sup[1]=p[split][1]; best.sup[2]=p[split][2];
    best.gap = 0.0f;
    float len = sqrtf(dot3(axis, axis));
    if (len <= 1e-9f) return best;
    float inv = 1.0f / len;
    for (int ori = 0; ori < 2; ++ori) {
        float sgn = (ori == 0) ? inv : -inv;
        float n[3] = { axis[0]*sgn, axis[1]*sgn, axis[2]*sgn };
        float dp0[3] = { p[0][0]-p[split][0], p[0][1]-p[split][1], p[0][2]-p[split][2] };
        float lo = dot3(n, dp0);
        if (split == 2) {
            float dp1[3] = { p[1][0]-p[split][0], p[1][1]-p[split][1], p[1][2]-p[split][2] };
            float q1 = dot3(n, dp1);
            if (q1 < lo) lo = q1;
        }
        float hi = 0.0f;
        int sup_k = split;
        for (int k = split + 1; k < 4; ++k) {
            float dpk[3] = { p[k][0]-p[split][0], p[k][1]-p[split][1], p[k][2]-p[split][2] };
            float q = dot3(n, dpk);
            if (q > hi) { hi = q; sup_k = k; }
        }
        float gap = lo - hi;
        if (gap > 0.0f) {
            best.n[0]=n[0]; best.n[1]=n[1]; best.n[2]=n[2];
            best.sup[0]=p[sup_k][0]; best.sup[1]=p[sup_k][1]; best.sup[2]=p[sup_k][2];
            best.gap = gap;
            return best;
        }
    }
    return best;
}

static inline CpuDatPlane cpu_dat_split_plane(const float p[4][3], int split, float eps) {
    float axis[3];
    if (split == 1) {
        float cl[3], bary[3];
        tri_closest_point(p[1], p[2], p[3], p[0], cl, bary);
        axis[0]=p[0][0]-cl[0]; axis[1]=p[0][1]-cl[1]; axis[2]=p[0][2]-cl[2];
    } else {
        float s, t;
        edge_edge_closest_st(p[0], p[1], p[2], p[3], 1e-10f, &s, &t);
        axis[0]=(p[0][0]+s*(p[1][0]-p[0][0]))-(p[2][0]+t*(p[3][0]-p[2][0]));
        axis[1]=(p[0][1]+s*(p[1][1]-p[0][1]))-(p[2][1]+t*(p[3][1]-p[2][1]));
        axis[2]=(p[0][2]+s*(p[1][2]-p[0][2]))-(p[2][2]+t*(p[3][2]-p[2][2]));
    }
    CpuDatPlane best = cpu_dat_certify(axis, p, split);
    if (best.gap >= 2.0f * eps) return best;
    if (split == 1) {
        float ab[3]={p[2][0]-p[1][0],p[2][1]-p[1][1],p[2][2]-p[1][2]};
        float ac[3]={p[3][0]-p[1][0],p[3][1]-p[1][1],p[3][2]-p[1][2]};
        float bc[3]={p[3][0]-p[2][0],p[3][1]-p[2][1],p[3][2]-p[2][2]};
        float axes[4][3];
        cpu_feature_cross(ab, ac, axes[0]);
        cross3(axes[0], ab, axes[1]);
        cross3(axes[0], ac, axes[2]);
        cross3(axes[0], bc, axes[3]);
        for (int i = 0; i < 4; ++i) {
            CpuDatPlane c = cpu_dat_certify(axes[i], p, split);
            if (c.gap > best.gap) best = c;
        }
    } else {
        float u[3]={p[1][0]-p[0][0],p[1][1]-p[0][1],p[1][2]-p[0][2]};
        float v[3]={p[3][0]-p[2][0],p[3][1]-p[2][1],p[3][2]-p[2][2]};
        float uu = dot3(u, u), vv = dot3(v, v);
        float axes[7][3], q[3];
        cpu_feature_cross(v, u, axes[0]);
        cpu_seg_pt(p[0], p[2], p[3], q); axes[1][0]=p[0][0]-q[0]; axes[1][1]=p[0][1]-q[1]; axes[1][2]=p[0][2]-q[2];
        cpu_seg_pt(p[1], p[2], p[3], q); axes[2][0]=p[1][0]-q[0]; axes[2][1]=p[1][1]-q[1]; axes[2][2]=p[1][2]-q[2];
        cpu_seg_pt(p[2], p[0], p[1], q); axes[3][0]=q[0]-p[2][0]; axes[3][1]=q[1]-p[2][1]; axes[3][2]=q[2]-p[2][2];
        cpu_seg_pt(p[3], p[0], p[1], q); axes[4][0]=q[0]-p[3][0]; axes[4][1]=q[1]-p[3][1]; axes[4][2]=q[2]-p[3][2];
        if (uu > 1e-18f) { float k = dot3(axis, u)/uu; axes[5][0]=axis[0]-k*u[0]; axes[5][1]=axis[1]-k*u[1]; axes[5][2]=axis[2]-k*u[2]; }
        else axes[5][0]=axes[5][1]=axes[5][2]=0.0f;
        if (vv > 1e-18f) { float k = dot3(axis, v)/vv; axes[6][0]=axis[0]-k*v[0]; axes[6][1]=axis[1]-k*v[1]; axes[6][2]=axis[2]-k*v[2]; }
        else axes[6][0]=axes[6][1]=axes[6][2]=0.0f;
        for (int i = 0; i < 7; ++i) {
            CpuDatPlane c = cpu_dat_certify(axes[i], p, split);
            if (c.gap > best.gap) best = c;
        }
    }
    return best;
}

static inline void dat_clip_vertex(
    int id, const float pos[3], const float dvec[3],
    const float n[3], const float plane[3], float sign, float eps, float gamma, float *fractions
) {
    float rel[3] = { pos[0]-plane[0], pos[1]-plane[1], pos[2]-plane[2] };
    float s0 = sign * dot3(n, rel) - eps;
    float s1 = s0 + sign * dot3(n, dvec);
    float t = 1.0f;
    if (s0 < 0.0f) t = (s1 >= s0) ? 1.0f : 0.0f;
    else if (s1 < 0.0f) {
        float denom = s0 - s1;
        t = clampf(s0 / (denom > 1e-12f ? denom : 1e-12f) * gamma, 0.0f, 1.0f);
    }
    if (t < fractions[id]) fractions[id] = t;
}

NEDO_EXPORT int nedo_dat_project(
    int N,
    const float *reference,
    const float *proposed,
    const float *current,
    const int32_t *faces,
    const int32_t *edges,
    int vt_count,
    const int32_t *vt_v,
    const int32_t *vt_f,
    int ee_count,
    const int32_t *ee_a,
    const int32_t *ee_b,
    float query_radius,
    float gamma,
    float *out_positions
) {
    float *disp = (float *)malloc((size_t)N * 3 * sizeof(float));
    float *frac = (float *)malloc((size_t)N * sizeof(float));
    if (!disp || !frac) {
        free(disp); free(frac);
        memcpy(out_positions, proposed, (size_t)N * 3 * sizeof(float));
        return 0;
    }
    for (int i = 0; i < N; ++i) {
        disp[i * 3 + 0] = proposed[i * 3 + 0] - current[i * 3 + 0];
        disp[i * 3 + 1] = proposed[i * 3 + 1] - current[i * 3 + 1];
        disp[i * 3 + 2] = proposed[i * 3 + 2] - current[i * 3 + 2];
        frac[i] = 1.0f;
    }

    for (int p_idx = 0; p_idx < vt_count; ++p_idx) {
        int v = vt_v[p_idx], f = vt_f[p_idx];
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        int ids[4] = { v, f0, f1, f2 };
        float pts[4][3], d[4][3], scale = 1.0f;
        for (int k = 0; k < 4; ++k) {
            for (int c = 0; c < 3; ++c) {
                pts[k][c] = current[ids[k]*3+c];
                d[k][c] = disp[ids[k]*3+c];
                float av = fabsf(pts[k][c]); if (av > scale) scale = av;
            }
        }
        float eps = cpu_dat_reps(scale);
        CpuDatPlane pl = cpu_dat_split_plane(pts, 1, eps);
        if (pl.gap <= 0.0f) continue;
        float ratio = 0.5f;
        if (pl.gap >= 2.0f * eps) {
            float v_app = -dot3(pl.n, d[0]); if (v_app < 0.0f) v_app = 0.0f;
            float t0 = dot3(pl.n, d[1]), t1 = dot3(pl.n, d[2]), t2 = dot3(pl.n, d[3]);
            float t_app = t0 > t1 ? t0 : t1; if (t2 > t_app) t_app = t2; if (t_app < 0.0f) t_app = 0.0f;
            float tot = v_app + t_app;
            if (tot > 0.0f) ratio = t_app / tot;
            float lo = eps / pl.gap; if (lo < 0.05f) lo = 0.05f;
            ratio = clampf(ratio, lo, 1.0f - lo);
        }
        float plane[3] = {
            pl.sup[0] + ratio * pl.gap * pl.n[0],
            pl.sup[1] + ratio * pl.gap * pl.n[1],
            pl.sup[2] + ratio * pl.gap * pl.n[2]
        };
        dat_clip_vertex(v,  pts[0], d[0], pl.n, plane,  1.0f, eps, gamma, frac);
        dat_clip_vertex(f0, pts[1], d[1], pl.n, plane, -1.0f, eps, gamma, frac);
        dat_clip_vertex(f1, pts[2], d[2], pl.n, plane, -1.0f, eps, gamma, frac);
        dat_clip_vertex(f2, pts[3], d[3], pl.n, plane, -1.0f, eps, gamma, frac);
    }

    for (int p_idx = 0; p_idx < ee_count; ++p_idx) {
        int ea = ee_a[p_idx], eb = ee_b[p_idx];
        int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
        int ids[4] = { i0, i1, j0, j1 };
        float pts[4][3], d[4][3], scale = 1.0f;
        for (int k = 0; k < 4; ++k) {
            for (int c = 0; c < 3; ++c) {
                pts[k][c] = current[ids[k]*3+c];
                d[k][c] = disp[ids[k]*3+c];
                float av = fabsf(pts[k][c]); if (av > scale) scale = av;
            }
        }
        float eps = cpu_dat_reps(scale);
        CpuDatPlane pl = cpu_dat_split_plane(pts, 2, eps);
        if (pl.gap <= 0.0f) continue;
        float ratio = 0.5f;
        if (pl.gap >= 2.0f * eps) {
            float a0a = -dot3(pl.n, d[0]), a1a = -dot3(pl.n, d[1]);
            float a_app = a0a > a1a ? a0a : a1a; if (a_app < 0.0f) a_app = 0.0f;
            float b0a = dot3(pl.n, d[2]), b1a = dot3(pl.n, d[3]);
            float b_app = b0a > b1a ? b0a : b1a; if (b_app < 0.0f) b_app = 0.0f;
            float tot = a_app + b_app;
            if (tot > 0.0f) ratio = b_app / tot;
            float lo = eps / pl.gap; if (lo < 0.05f) lo = 0.05f;
            ratio = clampf(ratio, lo, 1.0f - lo);
        }
        float plane[3] = {
            pl.sup[0] + ratio * pl.gap * pl.n[0],
            pl.sup[1] + ratio * pl.gap * pl.n[1],
            pl.sup[2] + ratio * pl.gap * pl.n[2]
        };
        dat_clip_vertex(i0, pts[0], d[0], pl.n, plane,  1.0f, eps, gamma, frac);
        dat_clip_vertex(i1, pts[1], d[1], pl.n, plane,  1.0f, eps, gamma, frac);
        dat_clip_vertex(j0, pts[2], d[2], pl.n, plane, -1.0f, eps, gamma, frac);
        dat_clip_vertex(j1, pts[3], d[3], pl.n, plane, -1.0f, eps, gamma, frac);
    }

    float radius = gamma * query_radius * 0.5f;
    float r2 = radius * radius;
    float refresh_lim = radius * (1.0f - 1e-6f);
    int needs_refresh = 0;

    for (int i = 0; i < N; ++i) {
        float f_i = frac[i];
        float dir[3] = { disp[i * 3 + 0] * f_i, disp[i * 3 + 1] * f_i, disp[i * 3 + 2] * f_i };
        float off[3] = {
            current[i * 3 + 0] - reference[i * 3 + 0],
            current[i * 3 + 1] - reference[i * 3 + 1],
            current[i * 3 + 2] - reference[i * 3 + 2]
        };
        float toff[3] = { off[0] + dir[0], off[1] + dir[1], off[2] + dir[2] };
        float budget = 1.0f;
        if (dot3(toff, toff) > r2) {
            float a = dot3(dir, dir);
            if (a > 0.0f) {
                float b = 2.0f * dot3(off, dir);
                float c = dot3(off, off) - r2;
                float disc = sqrtf(b * b - 4.0f * a * c > 0.0f ? b * b - 4.0f * a * c : 0.0f);
                float root = (b >= 0.0f)
                    ? (-2.0f * c / (b + disc > 1e-30f ? b + disc : 1e-30f))
                    : ((-b + disc) / (2.0f * a > 1e-30f ? 2.0f * a : 1e-30f));
                budget = clampf(root, 0.0f, 1.0f);
            }
        }
        float px = current[i * 3 + 0] + dir[0] * budget;
        float py = current[i * 3 + 1] + dir[1] * budget;
        float pz = current[i * 3 + 2] + dir[2] * budget;
        out_positions[i * 3 + 0] = px;
        out_positions[i * 3 + 1] = py;
        out_positions[i * 3 + 2] = pz;
        float rx = px - reference[i * 3 + 0], ry = py - reference[i * 3 + 1], rz = pz - reference[i * 3 + 2];
        if (budget < 1.0f || sqrtf(rx * rx + ry * ry + rz * rz) >= refresh_lim) {
            needs_refresh = 1;
        }
    }

    free(disp);
    free(frac);
    return needs_refresh;
}

/* =========================================================================
 * 5. Multi-Threaded Neural Network Forward Pass (113K-param LearnedOptimizer)
 * ========================================================================= */
enum {
    SGEMM_ACT_NONE = 0,
    SGEMM_ACT_SILU = 1,
    SGEMM_ACT_GELU = 2,
    SGEMM_ACT_ADD_DST = 3
};

static inline float silu_f(float v) {
    if (v > 40.0f) return v;
    if (v < -40.0f) return 0.0f;
    return v / (1.0f + expf(-v));
}

static inline float gelu_f(float v) {
    const float c = 0.7978845608028654f;
    float t = c * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(t));
}

static inline float nedo_apply_epilogue1(float v, const float *bias, float dst_old, int act) {
    if (bias) v += *bias;
    if (act == SGEMM_ACT_SILU) return silu_f(v);
    if (act == SGEMM_ACT_GELU) return gelu_f(v);
    if (act == SGEMM_ACT_ADD_DST) return dst_old + v;
    return v;
}

#if NEDO_USE_AVX2
static inline float nedo_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

static inline __m256 nedo_exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    __m256 fx = _mm256_round_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    __m256 r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

static inline __m256 nedo_tanh256_ps(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sign = _mm256_and_ps(x, sign_mask);
    __m256 ax = _mm256_andnot_ps(sign_mask, x);
    __m256 clamped = _mm256_min_ps(ax, _mm256_set1_ps(9.0f));
    __m256 e = nedo_exp256_ps(_mm256_mul_ps(clamped, _mm256_set1_ps(-2.0f)));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 res = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    __m256 small_mask = _mm256_cmp_ps(ax, _mm256_set1_ps(0.02f), _CMP_LT_OQ);
    __m256 ax2 = _mm256_mul_ps(ax, ax);
    __m256 small_val = _mm256_fnmadd_ps(_mm256_mul_ps(ax2, ax), _mm256_set1_ps(0.3333333333f), ax);
    res = _mm256_blendv_ps(res, small_val, small_mask);
    return _mm256_or_ps(res, sign);
}

static inline __m256 nedo_silu256_ps(__m256 v) {
    __m256 c = _mm256_max_ps(_mm256_min_ps(v, _mm256_set1_ps(40.0f)), _mm256_set1_ps(-40.0f));
    __m256 neg_c = _mm256_sub_ps(_mm256_setzero_ps(), c);
    __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), nedo_exp256_ps(neg_c));
    return _mm256_div_ps(v, denom);
}

static inline __m256 nedo_gelu256_ps(__m256 v) {
    __m256 v2 = _mm256_mul_ps(v, v);
    __m256 inner = _mm256_fmadd_ps(_mm256_mul_ps(v2, v), _mm256_set1_ps(0.044715f), v);
    __m256 t = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f), inner);
    __m256 th = nedo_tanh256_ps(t);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), v), _mm256_add_ps(_mm256_set1_ps(1.0f), th));
}

static inline __m256 nedo_apply_epilogue8(__m256 v, const float *bias, const float *dst, int act) {
    if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias));
    if (act == SGEMM_ACT_SILU) return nedo_silu256_ps(v);
    if (act == SGEMM_ACT_GELU) return nedo_gelu256_ps(v);
    if (act == SGEMM_ACT_ADD_DST) return _mm256_add_ps(v, _mm256_loadu_ps(dst));
    return v;
}

static void sgemm_rows_fused(
    int m0, int m1, int N, int K,
    const float *A, const float *B, const float *bias, float *C, int act
) {
    const int MC = 96;
    for (int i_blk = m0; i_blk < m1; i_blk += MC) {
        int i_end = i_blk + MC;
        if (i_end > m1) i_end = m1;

        int j = 0;
        for (; j + 16 <= N; j += 16) {
            const float *bj0 = bias ? (bias + j) : NULL;
            const float *bj1 = bias ? (bias + j + 8) : NULL;
            int i = i_blk;
            for (; i + 6 <= i_end; i += 6) {
                const float *a0 = A + (size_t)(i + 0) * K;
                const float *a1 = A + (size_t)(i + 1) * K;
                const float *a2 = A + (size_t)(i + 2) * K;
                const float *a3 = A + (size_t)(i + 3) * K;
                const float *a4 = A + (size_t)(i + 4) * K;
                const float *a5 = A + (size_t)(i + 5) * K;
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                const float *bk = B + j;
                for (int k = 0; k < K; ++k, bk += N) {
                    __m256 b0 = _mm256_loadu_ps(bk);
                    __m256 b1 = _mm256_loadu_ps(bk + 8);
                    __m256 av;
                    av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
                    av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
                    av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
                    av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
                    av = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
                    av = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
                }
                float *dst;
                dst = C + (size_t)(i + 0) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c00, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c01, bj1, dst + 8, act));
                dst = C + (size_t)(i + 1) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c10, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c11, bj1, dst + 8, act));
                dst = C + (size_t)(i + 2) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c20, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c21, bj1, dst + 8, act));
                dst = C + (size_t)(i + 3) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c30, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c31, bj1, dst + 8, act));
                dst = C + (size_t)(i + 4) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c40, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c41, bj1, dst + 8, act));
                dst = C + (size_t)(i + 5) * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c50, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c51, bj1, dst + 8, act));
            }
            for (; i < i_end; ++i) {
                const float *ai = A + (size_t)i * K;
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                const float *bk = B + j;
                for (int k = 0; k < K; ++k, bk += N) {
                    __m256 av = _mm256_broadcast_ss(ai + k);
                    c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk),     c0);
                    c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 8), c1);
                }
                float *dst = C + (size_t)i * N + j;
                _mm256_storeu_ps(dst,     nedo_apply_epilogue8(c0, bj0, dst,     act));
                _mm256_storeu_ps(dst + 8, nedo_apply_epilogue8(c1, bj1, dst + 8, act));
            }
        }
        if (j + 8 <= N) {
            const float *bj0 = bias ? (bias + j) : NULL;
            for (int i = i_blk; i < i_end; ++i) {
                const float *ai = A + (size_t)i * K;
                __m256 c0 = _mm256_setzero_ps();
                const float *bk = B + j;
                for (int k = 0; k < K; ++k, bk += N) {
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(ai + k), _mm256_loadu_ps(bk), c0);
                }
                float *dst = C + (size_t)i * N + j;
                _mm256_storeu_ps(dst, nedo_apply_epilogue8(c0, bj0, dst, act));
            }
            j += 8;
        }
        if (j < N) {
            for (int i = i_blk; i < i_end; ++i) {
                const float *ai = A + (size_t)i * K;
                float *dst = C + (size_t)i * N;
                for (int jj = j; jj < N; ++jj) {
                    float sum = 0.0f;
                    const float *bk = B + jj;
                    for (int k = 0; k < K; ++k, bk += N) sum += ai[k] * (*bk);
                    dst[jj] = nedo_apply_epilogue1(sum, bias ? (bias + jj) : NULL, dst[jj], act);
                }
            }
        }
    }
}
#else
static void sgemm_rows_fused(
    int m0, int m1, int N, int K,
    const float *A, const float *B, const float *bias, float *C, int act
) {
    for (int i = m0; i < m1; ++i) {
        const float *ai = A + (size_t)i * K;
        float *ci = C + (size_t)i * N;
        if (act != SGEMM_ACT_ADD_DST) {
            memset(ci, 0, (size_t)N * sizeof(float));
            for (int k = 0; k < K; ++k) {
                float aik = ai[k];
                const float *bk = B + (size_t)k * N;
                for (int j = 0; j < N; ++j) ci[j] += aik * bk[j];
            }
            if (bias || act != SGEMM_ACT_NONE) {
                for (int j = 0; j < N; ++j) {
                    ci[j] = nedo_apply_epilogue1(ci[j], bias ? (bias + j) : NULL, 0.0f, act);
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                float aik = ai[k];
                const float *bk = B + (size_t)k * N;
                for (int j = 0; j < N; ++j) ci[j] += aik * bk[j];
            }
            if (bias) {
                for (int j = 0; j < N; ++j) ci[j] += bias[j];
            }
        }
    }
}
#endif

static void sgemm_nn(int M, int N, int K, const float *A, const float *B, float *C) {
#if NEDO_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
#else
    sgemm_rows_fused(0, M, N, K, A, B, NULL, C, SGEMM_ACT_NONE);
#endif
}

static float *g_scratch = NULL;
static size_t g_scratch_cap = 0;

static float *ensure_scratch(size_t floats_needed) {
    if (floats_needed > g_scratch_cap) {
        size_t new_cap = floats_needed + (floats_needed >> 2) + 4096;
        float *p = (float *)realloc(g_scratch, new_cap * sizeof(float));
        if (!p) return NULL;
        g_scratch = p;
        g_scratch_cap = new_cap;
    }
    return g_scratch;
}

#if NEDO_USE_ACCELERATE
static void silu_range(int start, int end, int W, float *data, const float *bias, float *tmp) {
    int count = (end - start) * W;
    float *base = data + (size_t)start * W;
    float *tbase = tmp + (size_t)start * W;
    for (int i = start; i < end; ++i) {
        float *row = data + (size_t)i * W;
        float *trow = tmp + (size_t)i * W;
        for (int j = 0; j < W; ++j) {
            float v = row[j] + bias[j];
            row[j] = v;
            float c = v > 40.0f ? 40.0f : (v < -40.0f ? -40.0f : v);
            trow[j] = -c;
        }
    }
    vvexpf(tbase, tbase, &count);
    for (int k = 0; k < count; ++k) base[k] = base[k] / (1.0f + tbase[k]);
}

static void gelu_range(int start, int end, int W, float *data, const float *bias, float *tmp) {
    int count = (end - start) * W;
    float *base = data + (size_t)start * W;
    float *tbase = tmp + (size_t)start * W;
    const float c = 0.7978845608028654f;
    for (int i = start; i < end; ++i) {
        float *row = data + (size_t)i * W;
        float *trow = tmp + (size_t)i * W;
        for (int j = 0; j < W; ++j) {
            float v = row[j] + bias[j];
            row[j] = v;
            trow[j] = c * (v + 0.044715f * v * v * v);
        }
    }
    vvtanhf(tbase, tbase, &count);
    for (int k = 0; k < count; ++k) base[k] = 0.5f * base[k] * (1.0f + tbase[k]);
}
#endif

static void layer_norm_range(
    int start, int end, int W, const float *in, const float *gamma, const float *beta, float *out
) {
    const float inv_w = 1.0f / (float)W;
    for (int i = start; i < end; ++i) {
        const float *row = in + (size_t)i * W;
        float *dst = out + (size_t)i * W;
        float mean = 0.0f;
        int j = 0;
#if NEDO_USE_AVX2
        __m256 vsum = _mm256_setzero_ps();
        for (; j + 8 <= W; j += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(row + j));
        mean = nedo_hsum256_ps(vsum);
#endif
        for (; j < W; ++j) mean += row[j];
        mean *= inv_w;

        float var = 0.0f;
        j = 0;
#if NEDO_USE_AVX2
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        for (; j + 8 <= W; j += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + j), vmean);
            vvar = _mm256_fmadd_ps(d, d, vvar);
        }
        var = nedo_hsum256_ps(vvar);
#endif
        for (; j < W; ++j) {
            float d = row[j] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / sqrtf(var * inv_w + 1e-5f);
        j = 0;
#if NEDO_USE_AVX2
        __m256 vinv = _mm256_set1_ps(inv_std);
        for (; j + 8 <= W; j += 8) {
            __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vmean), vinv);
            __m256 r = _mm256_fmadd_ps(d, _mm256_loadu_ps(gamma + j), _mm256_loadu_ps(beta + j));
            _mm256_storeu_ps(dst + j, r);
        }
#endif
        for (; j < W; ++j) {
            dst[j] = (row[j] - mean) * inv_std * gamma[j] + beta[j];
        }
    }
}

static void csr_neighbor_mean_range(
    int start, int end, int W, const int32_t *row_ptr, const int32_t *neighbors,
    const float *in, float *out
) {
    for (int i = start; i < end; ++i) {
        int e0 = row_ptr[i];
        int e1 = row_ptr[i + 1];
        float inv_deg = 1.0f / (float)(e1 > e0 ? (e1 - e0) : 1);
        float *dst = out + (size_t)i * W;
        memset(dst, 0, (size_t)W * sizeof(float));
        for (int edge = e0; edge < e1; ++edge) {
            const float *src = in + (size_t)neighbors[edge] * W;
            int j = 0;
#if NEDO_USE_AVX2
            for (; j + 8 <= W; j += 8) {
                __m256 a = _mm256_loadu_ps(dst + j);
                __m256 b = _mm256_loadu_ps(src + j);
                _mm256_storeu_ps(dst + j, _mm256_add_ps(a, b));
            }
#endif
            for (; j < W; ++j) dst[j] += src[j];
        }
        int j = 0;
#if NEDO_USE_AVX2
        __m256 vscale = _mm256_set1_ps(inv_deg);
        for (; j + 8 <= W; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(dst + j), vscale));
        }
#endif
        for (; j < W; ++j) dst[j] *= inv_deg;
    }
}

#if NEDO_USE_GCD
static void parallel_for_chunks(int N, void (^body)(int start, int end)) {
    if (N >= 1024) {
        const int chunks = 8;
        int per = (N + chunks - 1) / chunks;
        dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            int s = (int)c * per;
            int e = s + per;
            if (e > N) e = N;
            if (s < e) body(s, e);
        });
        return;
    }
    body(0, N);
}
#endif

NEDO_EXPORT int nedo_network_forward_d1(
    int N, int W,
    const float *grad_in,
    const float *last_grad,
    const float *last_update,
    const float *log_scale_in,
    const uint8_t *pinned,
    const int32_t *neighbors,
    const int32_t *row_ptr,
    const float *enc_w0, const float *enc_b0,
    const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b,
    const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b,
    const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2,
    const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0,
    const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0,
    const float *scl_w2, const float *scl_b2,
    float *raw_grad_out,
    float *update_out,
    float *log_scale_out
) {
    const float tiny = 1.17549435e-38f;
    float peak = 0.0f;
    int free_verts = 0;
    for (int i = 0; i < N; ++i) {
        if (pinned[i]) {
            raw_grad_out[i * 3 + 0] = 0.0f;
            raw_grad_out[i * 3 + 1] = 0.0f;
            raw_grad_out[i * 3 + 2] = 0.0f;
        } else {
            free_verts++;
            for (int c = 0; c < 3; ++c) {
                float v = grad_in[i * 3 + c];
                raw_grad_out[i * 3 + c] = v;
                float av = fabsf(v);
                if (av > peak) peak = av;
            }
        }
    }

    float denom_peak = peak > 0.0f ? peak : 1.0f;
    double sum_sq = 0.0;
    for (int i = 0; i < N * 3; ++i) {
        float s = raw_grad_out[i] / denom_peak;
        sum_sq += (double)s * (double)s;
    }
    int free_count = free_verts * 3;
    if (free_count < 1) free_count = 1;
    double mean_sq = sum_sq / (double)free_count;
    if (mean_sq < (double)tiny) mean_sq = (double)tiny;
    float grad_rms = peak * (float)sqrt(mean_sq);
    if (grad_rms < tiny) grad_rms = tiny;
    float inv_grms = 1.0f / grad_rms;

    float inv_uscale[3];
    for (int c = 0; c < 3; ++c) {
        float us = expf(log_scale_in[c]);
        if (us < tiny) us = tiny;
        inv_uscale[c] = 1.0f / us;
    }

    size_t sz_feat = (size_t)N * 9;
    size_t sz_w = (size_t)N * (size_t)W;
    size_t sz_4w = (size_t)N * (size_t)(4 * W);
#if NEDO_USE_ACCELERATE
    /* Extra sz_4w slice for thread-safe vForce scratch */
    float *buf = ensure_scratch(sz_feat + sz_w * 3 + sz_4w * 2 + (size_t)N * 3 + (size_t)W * 2);
    if (!buf) return -1;

    float *feat = buf;
    float *h = feat + sz_feat;
    float *tmp1 = h + sz_w;
    float *tmp2 = tmp1 + sz_w;
    float *mlp_mid = tmp2 + sz_w;
    float *vforce_tmp = mlp_mid + sz_4w;
    float *dir_out = vforce_tmp + sz_4w;
    float *pooled = dir_out + (size_t)N * 3;
    float *scl_mid = pooled + (size_t)W;

    float iu0 = inv_uscale[0], iu1 = inv_uscale[1], iu2 = inv_uscale[2];
    parallel_for_chunks(N, ^(int s, int e) {
        float iu[3] = { iu0, iu1, iu2 };
        for (int i = s; i < e; ++i) {
            float *f = feat + (size_t)i * 9;
            int is_pin = pinned[i] ? 1 : 0;
            for (int c = 0; c < 3; ++c) {
                float rg = raw_grad_out[i * 3 + c];
                float lg = is_pin ? 0.0f : last_grad[i * 3 + c];
                float lu = is_pin ? 0.0f : last_update[i * 3 + c];
                f[c]     = 10.0f * tanhf((rg * inv_grms) * 0.1f);
                f[3 + c] = 10.0f * tanhf((lg * inv_grms) * 0.1f);
                f[6 + c] = 10.0f * tanhf((lu * iu[c]) * 0.1f);
            }
        }
    });

    /* Input encoder */
    sgemm_nn(N, W, 9, feat, enc_w0, tmp1);
    parallel_for_chunks(N, ^(int s, int e) { silu_range(s, e, W, tmp1, enc_b0, vforce_tmp); });
    sgemm_nn(N, W, W, tmp1, enc_w2, h);
    parallel_for_chunks(N, ^(int s, int e) {
        for (int i = s; i < e; ++i) {
            float *row = h + (size_t)i * W;
            for (int j = 0; j < W; ++j) row[j] += enc_b2[j];
        }
    });

    /* Block 0: LayerNorm -> CSR Neighbor Mean -> Projection -> Residual */
    parallel_for_chunks(N, ^(int s, int e) { layer_norm_range(s, e, W, h, b0_n1_w, b0_n1_b, tmp1); });
    parallel_for_chunks(N, ^(int s, int e) { csr_neighbor_mean_range(s, e, W, row_ptr, neighbors, tmp1, tmp2); });
    sgemm_nn(N, W, W, tmp2, b0_proj_w, tmp1);
    parallel_for_chunks(N, ^(int s, int e) {
        for (int i = s; i < e; ++i) {
            float *hi = h + (size_t)i * W;
            const float *pi = tmp1 + (size_t)i * W;
            for (int j = 0; j < W; ++j) hi[j] += pi[j] + b0_proj_b[j];
        }
    });

    /* Block 0 MLP */
    parallel_for_chunks(N, ^(int s, int e) { layer_norm_range(s, e, W, h, b0_n2_w, b0_n2_b, tmp1); });
    sgemm_nn(N, 4 * W, W, tmp1, b0_mlp_w0, mlp_mid);
    parallel_for_chunks(N, ^(int s, int e) { gelu_range(s, e, 4 * W, mlp_mid, b0_mlp_b0, vforce_tmp); });
    sgemm_nn(N, W, 4 * W, mlp_mid, b0_mlp_w2, tmp1);
    parallel_for_chunks(N, ^(int s, int e) {
        for (int i = s; i < e; ++i) {
            float *hi = h + (size_t)i * W;
            const float *mi = tmp1 + (size_t)i * W;
            for (int j = 0; j < W; ++j) hi[j] += mi[j] + b0_mlp_b2[j];
        }
    });

    /* Output LayerNorm */
    parallel_for_chunks(N, ^(int s, int e) { layer_norm_range(s, e, W, h, out_n_w, out_n_b, tmp1); });

    /* Direction head */
    sgemm_nn(N, W, W, tmp1, dir_w0, tmp2);
    parallel_for_chunks(N, ^(int s, int e) { silu_range(s, e, W, tmp2, dir_b0, vforce_tmp); });
    sgemm_nn(N, 3, W, tmp2, dir_w2, dir_out);

    /* Scale head on mean-pooled features */
    memset(pooled, 0, (size_t)W * sizeof(float));
    float inv_n = 1.0f / (float)(N > 0 ? N : 1);
    for (int i = 0; i < N; ++i) {
        const float *row = tmp1 + (size_t)i * W;
        for (int j = 0; j < W; ++j) pooled[j] += row[j];
    }
    for (int j = 0; j < W; ++j) pooled[j] *= inv_n;

    sgemm_nn(1, W, W, pooled, scl_w0, scl_mid);
    for (int j = 0; j < W; ++j) scl_mid[j] = silu_f(scl_mid[j] + scl_b0[j]);

    float ctrl_raw[3];
    sgemm_nn(1, 3, W, scl_mid, scl_w2, ctrl_raw);
    float se0, se1, se2;
    {
        float scale_exp[3];
        for (int c = 0; c < 3; ++c) {
            float ctrl = 2.0f * tanhf((ctrl_raw[c] + scl_b2[c]) * 0.5f) - 1.0f;
            float ls = log_scale_in[c] + ctrl;
            if (ls < -20.0f) ls = -20.0f;
            log_scale_out[c] = ls;
            scale_exp[c] = expf(ls);
        }
        se0 = scale_exp[0]; se1 = scale_exp[1]; se2 = scale_exp[2];
    }

    parallel_for_chunks(N, ^(int s, int e) {
        float se[3] = { se0, se1, se2 };
        for (int i = s; i < e; ++i) {
            for (int c = 0; c < 3; ++c) {
                float d = tanhf(dir_out[i * 3 + c] + dir_b2[c]);
                update_out[i * 3 + c] = se[c] * d;
            }
        }
    });
#else
    /* Fused single-parallel-region AVX2/FMA3 + OpenMP forward pass */
    int n_threads = 1;
#ifdef _OPENMP
    if (N >= 64) {
        int max_t = omp_get_max_threads();
        /* Prefer physical-core count (~half of SMT logical threads when >= 12) for FMA-heavy GEMM */
        n_threads = (max_t >= 12) ? (max_t / 2) : max_t;
        if (n_threads > 16) n_threads = 16;
        if (n_threads < 1) n_threads = 1;
        if (N / n_threads < 12) {
            n_threads = N / 12;
            if (n_threads < 1) n_threads = 1;
        }
    }
#endif
    float *buf = ensure_scratch(
        sz_feat + sz_w * 3 + sz_4w + (size_t)N * 3 + (size_t)(n_threads + 2) * (size_t)W
    );
    if (!buf) return -1;

    float *feat = buf;
    float *h = feat + sz_feat;
    float *tmp1 = h + sz_w;
    float *tmp2 = tmp1 + sz_w;
    float *mlp_mid = tmp2 + sz_w;
    float *dir_out = mlp_mid + sz_4w;
    float *pooled = dir_out + (size_t)N * 3;
    float *scl_mid = pooled + (size_t)W;
    float *pool_partials = scl_mid + (size_t)W;

    float iu0 = inv_uscale[0], iu1 = inv_uscale[1], iu2 = inv_uscale[2];
    float scale_exp_shared[3] = { 0.0f, 0.0f, 0.0f };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0;
        int nth = 1;
#endif
        int per = (N + nth - 1) / nth;
        int m0 = tid * per;
        int m1 = m0 + per;
        if (m0 > N) m0 = N;
        if (m1 > N) m1 = N;

        /* 1. Input feature normalization */
        if (m0 < m1) {
            float iu[3] = { iu0, iu1, iu2 };
            for (int i = m0; i < m1; ++i) {
                float *f = feat + (size_t)i * 9;
                int is_pin = pinned[i] ? 1 : 0;
                for (int c = 0; c < 3; ++c) {
                    float rg = raw_grad_out[i * 3 + c];
                    float lg = is_pin ? 0.0f : last_grad[i * 3 + c];
                    float lu = is_pin ? 0.0f : last_update[i * 3 + c];
                    f[c]     = 10.0f * tanhf((rg * inv_grms) * 0.1f);
                    f[3 + c] = 10.0f * tanhf((lg * inv_grms) * 0.1f);
                    f[6 + c] = 10.0f * tanhf((lu * iu[c]) * 0.1f);
                }
            }

            /* 2. Input encoder + Block 0 pre-norm (all per-row local!) */
            sgemm_rows_fused(m0, m1, W, 9, feat, enc_w0, enc_b0, tmp1, SGEMM_ACT_SILU);
            sgemm_rows_fused(m0, m1, W, W, tmp1, enc_w2, enc_b2, h, SGEMM_ACT_NONE);
            layer_norm_range(m0, m1, W, h, b0_n1_w, b0_n1_b, tmp1);
        }

#ifdef _OPENMP
#pragma omp barrier
#endif

        /* 3. CSR neighbor mean (reads all rows of tmp1, writes own rows of tmp2) */
        if (m0 < m1) {
            csr_neighbor_mean_range(m0, m1, W, row_ptr, neighbors, tmp1, tmp2);
        }

#ifdef _OPENMP
#pragma omp barrier
#endif

        /* 4. Block 0 projection + MLP + Output LayerNorm + Direction Head (100% per-row local!) */
        float *my_pool = pool_partials + (size_t)tid * (size_t)W;
        memset(my_pool, 0, (size_t)W * sizeof(float));
        if (m0 < m1) {
            sgemm_rows_fused(m0, m1, W, W, tmp2, b0_proj_w, b0_proj_b, h, SGEMM_ACT_ADD_DST);
            layer_norm_range(m0, m1, W, h, b0_n2_w, b0_n2_b, tmp1);
            sgemm_rows_fused(m0, m1, 4 * W, W, tmp1, b0_mlp_w0, b0_mlp_b0, mlp_mid, SGEMM_ACT_GELU);
            sgemm_rows_fused(m0, m1, W, 4 * W, mlp_mid, b0_mlp_w2, b0_mlp_b2, h, SGEMM_ACT_ADD_DST);
            layer_norm_range(m0, m1, W, h, out_n_w, out_n_b, tmp1);

            /* Accumulate thread-local mean-pool sum while tmp1 is hot in L2 cache */
            for (int i = m0; i < m1; ++i) {
                const float *row = tmp1 + (size_t)i * W;
                int j = 0;
#if NEDO_USE_AVX2
                for (; j + 8 <= W; j += 8) {
                    _mm256_storeu_ps(my_pool + j, _mm256_add_ps(_mm256_loadu_ps(my_pool + j), _mm256_loadu_ps(row + j)));
                }
#endif
                for (; j < W; ++j) my_pool[j] += row[j];
            }

            /* Direction head */
            sgemm_rows_fused(m0, m1, W, W, tmp1, dir_w0, dir_b0, tmp2, SGEMM_ACT_SILU);
            sgemm_rows_fused(m0, m1, 3, W, tmp2, dir_w2, dir_b2, dir_out, SGEMM_ACT_NONE);
        }

#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
        {
            memset(pooled, 0, (size_t)W * sizeof(float));
            float inv_n = 1.0f / (float)(N > 0 ? N : 1);
            for (int t = 0; t < nth; ++t) {
                const float *tp = pool_partials + (size_t)t * (size_t)W;
                for (int j = 0; j < W; ++j) pooled[j] += tp[j];
            }
            for (int j = 0; j < W; ++j) pooled[j] *= inv_n;

            sgemm_rows_fused(0, 1, W, W, pooled, scl_w0, scl_b0, scl_mid, SGEMM_ACT_SILU);
            float ctrl_raw[3];
            sgemm_rows_fused(0, 1, 3, W, scl_mid, scl_w2, scl_b2, ctrl_raw, SGEMM_ACT_NONE);
            for (int c = 0; c < 3; ++c) {
                float ctrl = 2.0f * tanhf(ctrl_raw[c] * 0.5f) - 1.0f;
                float ls = log_scale_in[c] + ctrl;
                if (ls < -20.0f) ls = -20.0f;
                log_scale_out[c] = ls;
                scale_exp_shared[c] = expf(ls);
            }
        }

        /* 5. Final vertex update */
        if (m0 < m1) {
            float se0 = scale_exp_shared[0];
            float se1 = scale_exp_shared[1];
            float se2 = scale_exp_shared[2];
            for (int i = m0; i < m1; ++i) {
                update_out[i * 3 + 0] = se0 * tanhf(dir_out[i * 3 + 0]);
                update_out[i * 3 + 1] = se1 * tanhf(dir_out[i * 3 + 1]);
                update_out[i * 3 + 2] = se2 * tanhf(dir_out[i * 3 + 2]);
            }
        }
    }
#endif

    return 0;
}

NEDO_EXPORT const char *nedo_backend_info(void) {
#if NEDO_USE_ACCELERATE && NEDO_USE_GCD
    return "Native C99 + Accelerate BLAS + GCD Multi-Core";
#elif NEDO_USE_ACCELERATE
    return "Native C99 + Apple Accelerate BLAS";
#elif NEDO_USE_AVX2 && defined(_OPENMP)
    return "Native C99 + AVX2/FMA3 + OpenMP Multi-Core";
#elif NEDO_USE_AVX2
    return "Native C99 + AVX2/FMA3";
#elif defined(_OPENMP)
    return "Native C99 + OpenMP Multi-Core";
#else
    return "Native C99";
#endif
}

/* Optional zero-dependency runtime OpenCL GPU backend */
#include "nedo_ocl_impl.h"
#include "nedo_rigid.h"
#include "nedo_rigid_solver.h"

/* A playback restart can reuse a dead world's allocations immediately. Only
 * discard the capacity on session teardown, when there may be no next frame. */
NEDO_EXPORT void nedo_gpu_retire_rigid_world(uint64_t world_id) {
    for (int i = 0; i < NEDO_RIGID_WORLD_SLOTS; ++i) {
        if (g_ocl_rworlds[i].world_id == world_id) {
            g_ocl_rworlds[i].world_id = 0;
            return;
        }
    }
}

#define DROP(name) ocl_release_cl_buf(&p->d_##name, &p->cap_##name)
static void ocl_free_rigid_world(NedoOclRigidWorld *p) {
    DROP(pos); DROP(rot); DROP(vel); DROP(omega); DROP(history); DROP(log_scale);
    DROP(pos_d); DROP(rot_d); DROP(vel_d); DROP(omega_d); DROP(gpos_d); DROP(anchors_d);
    DROP(materials); DROP(bparams); DROP(links); DROP(joints); DROP(is_child); DROP(in_joint);
    DROP(rope_spans); DROP(joint_spans); DROP(slices); DROP(points); DROP(normals); DROP(edges);
    DROP(skip); DROP(groups); DROP(rows); DROP(neighbors); DROP(targets);
    DROP(prev_tpos); DROP(prev_trot); DROP(curr_tpos); DROP(curr_trot);
    DROP(spos); DROP(srot); DROP(gpos); DROP(grot); DROP(world_pts); DROP(aabb_lo); DROP(aabb_hi);
    DROP(island); DROP(anchored); DROP(drift); DROP(tot_mass); DROP(grad); DROP(motion);
    DROP(grp_buf); DROP(rope_rows); DROP(hit_count); DROP(hit_ids); DROP(hit_data);
    DROP(inv_I); DROP(pgs_acc); DROP(feat_f16); DROP(feat_f32); DROP(hidden); DROP(norm);
    DROP(mid); DROP(wide); DROP(pool_acc); DROP(dir_out);
    free(p->h_target_f);
    free(p->h_conv_f);
    memset(p, 0, sizeof(*p));
}

static void ocl_free_collider(NedoOclColliderBVH *p) {
    ocl_col_sync_in_flight(p);
    DROP(prev_verts); DROP(curr_verts); DROP(tris); DROP(node_lo); DROP(node_hi);
    DROP(node_lr); DROP(node_skip); DROP(tri_order); DROP(parent); DROP(leaf_nodes);
    DROP(visit); DROP(sdf_buf);
    if (p->d_sdf_img) g_ocl.clReleaseMemObject(p->d_sdf_img);
    nedo_bvh_free(&p->host_bvh);
    free(p->host_prev_verts); free(p->host_curr_verts); free(p->host_tris);
    free(p->host_parent); free(p->host_leaves);
    memset(p, 0, sizeof(*p));
}

static void ocl_free_work(NedoOclWork *p) {
    DROP(candidate); DROP(proposed); DROP(target); DROP(inertial); DROP(current); DROP(grad);
    DROP(raw_grad); DROP(last_grad); DROP(last_update); DROP(update_out);
    DROP(log_scale_a); DROP(log_scale_b); DROP(scale_exp); DROP(scalars);
    DROP(feat); DROP(h); DROP(tmp1); DROP(tmp2); DROP(mlp_mid); DROP(dir_out); DROP(pool_part);
    DROP(body_pts); DROP(body_disp); DROP(body_nrm); DROP(pin_prev); DROP(pin_curr);
    DROP(sc_ref); DROP(dat_disp); DROP(dat_frac); DROP(flag_a); DROP(flag_b); DROP(sc_overflow);
    DROP(v_boxes); DROP(f_boxes); DROP(e_boxes); DROP(v_head); DROP(v_next); DROP(v_cell);
    DROP(e_head); DROP(e_next); DROP(e_cell); DROP(vt_v); DROP(vt_f); DROP(ee_a); DROP(ee_b);
    DROP(sc_counts); DROP(grab_tgt_k); DROP(tiny_diag); DROP(no_self_body);
    DROP(sc_body_icount); DROP(sc_body_ibox); DROP(sc_body_any); DROP(pred_body_active);
    DROP(pred_body_any); DROP(body_ranges); DROP(pair_ab); DROP(pair_ibox); DROP(pair_count);
    DROP(ogc_r);
    free(p->host_no_self_body);
    memset(p, 0, sizeof(*p));
}
#undef DROP

/* Keep the OpenCL program, learned weights and any independently owned solvers. */
NEDO_EXPORT void nedo_gpu_release_unused(void) {
    for (int i = 0; i < NEDO_RIGID_WORLD_SLOTS; ++i) {
        NedoOclRigidWorld *rw = &g_ocl_rworlds[i];
        if (!rw->world_id && rw->last_used) ocl_free_rigid_world(rw);
    }
    if (g_ocl_scratch_mesh.mesh_id) return;
    for (int i = 0; i < g_ocl_mesh_cap; ++i) if (g_ocl_meshes[i].mesh_id) return;
    for (int i = 0; i < g_skin_cap; ++i) if (g_skins[i].mesh_id) return;
    ocl_free_collider(&g_ocl_col);
    ocl_free_collider(&g_ocl_col_static);
    ocl_free_work(&g_ocl_work);
    ocl_release_mesh_slot_buffers(&g_ocl_scratch_mesh);
    for (int i = 0; i < g_ocl_mesh_cap; ++i) ocl_release_mesh_slot_buffers(&g_ocl_meshes[i]);
    for (int i = 0; i < g_skin_cap; ++i) ocl_skin_release_buffers(&g_skins[i]);
    free(g_ocl_meshes); g_ocl_meshes = NULL; g_ocl_mesh_cap = 0;
    free(g_skins); g_skins = NULL; g_skin_cap = 0;
    free(g_scratch); g_scratch = NULL; g_scratch_cap = 0;
}

/* Exact Möller triangle-triangle self-intersection auditor (BVH + OpenMP) */
NEDO_EXPORT int nedo_audit_intersections(
    const float *verts, int num_verts,
    const int32_t *faces, int num_faces
) {
    return nedo_count_self_intersections(verts, num_verts, faces, num_faces);
}

#include "nedo_frame.h"
