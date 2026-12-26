/*
 * nedo_bvh.h — Fast flat binary BVH builder/refitter for GPU body collider queries
 *              and exact Möller triangle-triangle self-intersection auditor.
 */
#ifndef NEDO_BVH_H
#define NEDO_BVH_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int num_nodes;
    int num_tris;
    float   *node_lo;   /* (num_nodes, 4) xyz + pad */
    float   *node_hi;   /* (num_nodes, 4) xyz + pad */
    int32_t *node_lr;   /* (num_nodes, 2): internal -> (left>=0, right>=0); leaf -> (~start<0, end) */
    int32_t *node_skip; /* (num_nodes,) stackless Rope-BVH pre-order miss/next pointer (-1 = end) */
    int32_t *tri_order; /* (num_tris,) */
} NedoFlatBVH;

static void nedo_bvh_free(NedoFlatBVH *b) {
    free(b->node_lo);
    free(b->node_hi);
    free(b->node_lr);
    free(b->node_skip);
    free(b->tri_order);
    memset(b, 0, sizeof(*b));
}

static inline int nedo_vec3_finite(const float p[3]) {
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

static inline void nedo_aabb_grow(float lo[3], float hi[3], const float p[3]) {
    if (p[0] < lo[0]) lo[0] = p[0];
    if (p[1] < lo[1]) lo[1] = p[1];
    if (p[2] < lo[2]) lo[2] = p[2];
    if (p[0] > hi[0]) hi[0] = p[0];
    if (p[1] > hi[1]) hi[1] = p[1];
    if (p[2] > hi[2]) hi[2] = p[2];
}

typedef struct {
    const float *tri_lo;
    const float *tri_hi;
    const float *tri_ctr;
    int32_t *order;
    float *node_lo;
    float *node_hi;
    int32_t *node_lr;
    int32_t *node_skip;
    int node_count;
    int max_nodes;
} NedoBvhBuildCtx;

static int nedo_bvh_build_rec(NedoBvhBuildCtx *ctx, int start, int end, int depth) {
    int node = ctx->node_count++;
    float lo[3] = {  1e30f,  1e30f,  1e30f };
    float hi[3] = { -1e30f, -1e30f, -1e30f };
    float clo[3] = {  1e30f,  1e30f,  1e30f };
    float chi[3] = { -1e30f, -1e30f, -1e30f };

    for (int i = start; i < end; ++i) {
        int t = ctx->order[i];
        nedo_aabb_grow(lo, hi, ctx->tri_lo + t * 3);
        nedo_aabb_grow(lo, hi, ctx->tri_hi + t * 3);
        nedo_aabb_grow(clo, chi, ctx->tri_ctr + t * 3);
    }

    ctx->node_lo[node * 4 + 0] = lo[0];
    ctx->node_lo[node * 4 + 1] = lo[1];
    ctx->node_lo[node * 4 + 2] = lo[2];
    ctx->node_lo[node * 4 + 3] = 0.0f;
    ctx->node_hi[node * 4 + 0] = hi[0];
    ctx->node_hi[node * 4 + 1] = hi[1];
    ctx->node_hi[node * 4 + 2] = hi[2];
    ctx->node_hi[node * 4 + 3] = 0.0f;

    int count = end - start;
    if (count <= 4 || depth >= 28 || ctx->node_count + 2 >= ctx->max_nodes) {
        ctx->node_lr[node * 2 + 0] = ~start; /* negative => leaf */
        ctx->node_lr[node * 2 + 1] = end;
        ctx->node_skip[node] = ctx->node_count;
        return node;
    }

    int axis = 0;
    float ex = chi[0] - clo[0], ey = chi[1] - clo[1], ez = chi[2] - clo[2];
    if (ey > ex) { axis = 1; ex = ey; }
    if (ez > ex) { axis = 2; }
    float split = 0.5f * (clo[axis] + chi[axis]);

    int mid = start;
    for (int i = start; i < end; ++i) {
        if (ctx->tri_ctr[ctx->order[i] * 3 + axis] < split) {
            int32_t tmp = ctx->order[mid];
            ctx->order[mid] = ctx->order[i];
            ctx->order[i] = tmp;
            mid++;
        }
    }
    if (mid == start || mid == end) {
        mid = start + (count >> 1);
    }

    int left = nedo_bvh_build_rec(ctx, start, mid, depth + 1);
    int right = nedo_bvh_build_rec(ctx, mid, end, depth + 1);
    ctx->node_lr[node * 2 + 0] = left;
    ctx->node_lr[node * 2 + 1] = right;
    ctx->node_skip[node] = ctx->node_count;
    return node;
}

static int nedo_bvh_build(
    const float *verts, int num_verts,
    const int32_t *tris, int num_tris,
    NedoFlatBVH *out
) {
    if (!out) return 0;
    nedo_bvh_free(out);
    if (num_verts <= 0 || num_tris <= 0 || !verts || !tris) return 0;
    if (num_tris > (INT32_MAX - 4) / 2) return 0;

    int max_nodes = num_tris * 2 + 4;
    out->node_lo   = (float *)malloc((size_t)max_nodes * 4 * sizeof(float));
    out->node_hi   = (float *)malloc((size_t)max_nodes * 4 * sizeof(float));
    out->node_lr   = (int32_t *)malloc((size_t)max_nodes * 2 * sizeof(int32_t));
    out->node_skip = (int32_t *)malloc((size_t)max_nodes * sizeof(int32_t));
    out->tri_order = (int32_t *)malloc((size_t)num_tris * sizeof(int32_t));
    float *tlo = (float *)malloc((size_t)num_tris * 3 * sizeof(float));
    float *thi = (float *)malloc((size_t)num_tris * 3 * sizeof(float));
    float *tct = (float *)malloc((size_t)num_tris * 3 * sizeof(float));
    if (!out->node_lo || !out->node_hi || !out->node_lr || !out->node_skip || !out->tri_order || !tlo || !thi || !tct) {
        free(tlo); free(thi); free(tct);
        nedo_bvh_free(out);
        return 0;
    }

    int bad = 0;
    int f;
#ifdef _OPENMP
#pragma omp parallel for reduction(|:bad) if(num_tris >= 4096)
#endif
    for (f = 0; f < num_tris; ++f) {
        out->tri_order[f] = f;
        int i0 = tris[(size_t)f * 3 + 0];
        int i1 = tris[(size_t)f * 3 + 1];
        int i2 = tris[(size_t)f * 3 + 2];
        if ((unsigned)i0 >= (unsigned)num_verts ||
            (unsigned)i1 >= (unsigned)num_verts ||
            (unsigned)i2 >= (unsigned)num_verts) {
            bad = 1;
            continue;
        }
        const float *a = verts + (size_t)i0 * 3;
        const float *b = verts + (size_t)i1 * 3;
        const float *c = verts + (size_t)i2 * 3;
        if (!nedo_vec3_finite(a) || !nedo_vec3_finite(b) || !nedo_vec3_finite(c)) {
            bad = 1;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            float mn = a[k] < b[k] ? a[k] : b[k]; if (c[k] < mn) mn = c[k];
            float mx = a[k] > b[k] ? a[k] : b[k]; if (c[k] > mx) mx = c[k];
            tlo[(size_t)f * 3 + k] = mn;
            thi[(size_t)f * 3 + k] = mx;
            tct[(size_t)f * 3 + k] = (a[k] + b[k] + c[k]) * (1.0f / 3.0f);
        }
    }
    if (bad) {
        free(tlo); free(thi); free(tct);
        nedo_bvh_free(out);
        return 0;
    }

    NedoBvhBuildCtx ctx;
    ctx.tri_lo = tlo; ctx.tri_hi = thi; ctx.tri_ctr = tct;
    ctx.order = out->tri_order;
    ctx.node_lo = out->node_lo; ctx.node_hi = out->node_hi; ctx.node_lr = out->node_lr;
    ctx.node_skip = out->node_skip;
    ctx.node_count = 0; ctx.max_nodes = max_nodes;
    nedo_bvh_build_rec(&ctx, 0, num_tris, 0);

    out->num_nodes = ctx.node_count;
    out->num_tris = num_tris;
    for (int i = 0; i < out->num_nodes; ++i) {
        if (out->node_skip[i] >= out->num_nodes) out->node_skip[i] = -1;
    }
    free(tlo); free(thi); free(tct);
    return 1;
}

static inline int nedo_bvh_refit_node(
    NedoFlatBVH *bvh,
    int n,
    const float *prev_verts,
    const float *curr_verts,
    int num_verts,
    const int32_t *tris,
    int num_tris,
    int use_prev
) {
    int l = bvh->node_lr[(size_t)n * 2 + 0];
    int r = bvh->node_lr[(size_t)n * 2 + 1];
    float lo[3] = {  FLT_MAX,  FLT_MAX,  FLT_MAX };
    float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

    if (l < 0) {
        int s = ~l;
        if (s < 0 || r <= s || r > num_tris) return 0;
        if (use_prev) {
            for (int j = s; j < r; ++j) {
                int f = bvh->tri_order[j];
                if ((unsigned)f >= (unsigned)num_tris) return 0;
                int i0 = tris[(size_t)f * 3 + 0];
                int i1 = tris[(size_t)f * 3 + 1];
                int i2 = tris[(size_t)f * 3 + 2];
                if ((unsigned)i0 >= (unsigned)num_verts ||
                    (unsigned)i1 >= (unsigned)num_verts ||
                    (unsigned)i2 >= (unsigned)num_verts) {
                    return 0;
                }
                const float *ca = curr_verts + (size_t)i0 * 3;
                const float *cb = curr_verts + (size_t)i1 * 3;
                const float *cc = curr_verts + (size_t)i2 * 3;
                const float *pa = prev_verts + (size_t)i0 * 3;
                const float *pb = prev_verts + (size_t)i1 * 3;
                const float *pc = prev_verts + (size_t)i2 * 3;
                if (!nedo_vec3_finite(ca) || !nedo_vec3_finite(cb) || !nedo_vec3_finite(cc) ||
                    !nedo_vec3_finite(pa) || !nedo_vec3_finite(pb) || !nedo_vec3_finite(pc)) {
                    return 0;
                }
                nedo_aabb_grow(lo, hi, ca);
                nedo_aabb_grow(lo, hi, cb);
                nedo_aabb_grow(lo, hi, cc);
                nedo_aabb_grow(lo, hi, pa);
                nedo_aabb_grow(lo, hi, pb);
                nedo_aabb_grow(lo, hi, pc);
            }
        } else {
            for (int j = s; j < r; ++j) {
                int f = bvh->tri_order[j];
                if ((unsigned)f >= (unsigned)num_tris) return 0;
                int i0 = tris[(size_t)f * 3 + 0];
                int i1 = tris[(size_t)f * 3 + 1];
                int i2 = tris[(size_t)f * 3 + 2];
                if ((unsigned)i0 >= (unsigned)num_verts ||
                    (unsigned)i1 >= (unsigned)num_verts ||
                    (unsigned)i2 >= (unsigned)num_verts) {
                    return 0;
                }
                const float *ca = curr_verts + (size_t)i0 * 3;
                const float *cb = curr_verts + (size_t)i1 * 3;
                const float *cc = curr_verts + (size_t)i2 * 3;
                if (!nedo_vec3_finite(ca) || !nedo_vec3_finite(cb) || !nedo_vec3_finite(cc)) {
                    return 0;
                }
                nedo_aabb_grow(lo, hi, ca);
                nedo_aabb_grow(lo, hi, cb);
                nedo_aabb_grow(lo, hi, cc);
            }
        }
    } else {
        if (l <= n || r <= n || l >= bvh->num_nodes || r >= bvh->num_nodes) return 0;
        const float *llo = bvh->node_lo + (size_t)l * 4;
        const float *lhi = bvh->node_hi + (size_t)l * 4;
        const float *rlo = bvh->node_lo + (size_t)r * 4;
        const float *rhi = bvh->node_hi + (size_t)r * 4;
        for (int k = 0; k < 3; ++k) {
            lo[k] = llo[k] < rlo[k] ? llo[k] : rlo[k];
            hi[k] = lhi[k] > rhi[k] ? lhi[k] : rhi[k];
        }
    }

    bvh->node_lo[(size_t)n * 4 + 0] = lo[0];
    bvh->node_lo[(size_t)n * 4 + 1] = lo[1];
    bvh->node_lo[(size_t)n * 4 + 2] = lo[2];
    bvh->node_lo[(size_t)n * 4 + 3] = 0.0f;
    bvh->node_hi[(size_t)n * 4 + 0] = hi[0];
    bvh->node_hi[(size_t)n * 4 + 1] = hi[1];
    bvh->node_hi[(size_t)n * 4 + 2] = hi[2];
    bvh->node_hi[(size_t)n * 4 + 3] = 0.0f;
    return 1;
}

/* Recompute flat BVH node AABBs bottom-up from scratch (never accumulating old bounds).
 * When prev_verts is non-NULL and distinct from curr_verts, bounds cover swept [prev, curr]. */
static int nedo_bvh_refit(
    NedoFlatBVH *bvh,
    const float *prev_verts,
    const float *curr_verts,
    int num_verts,
    const int32_t *tris,
    int num_tris
) {
    if (!bvh || !curr_verts || !tris || num_verts <= 0 || num_tris <= 0) return 0;
    if (bvh->num_nodes <= 0 || bvh->num_tris != num_tris) return 0;
    if (!bvh->node_lo || !bvh->node_hi || !bvh->node_lr || !bvh->tri_order) return 0;

    const int use_prev = (prev_verts != NULL && prev_verts != curr_verts);

#ifdef _OPENMP
    if (bvh->num_nodes >= 2048) {
        /* Split top levels of the pre-order flat BVH into up to 16 disjoint contiguous subtrees. */
        int sub_start[16], sub_end[16], n_sub = 1;
        int ancestors[16], n_anc = 0;
        int can_split = 1;
        sub_start[0] = 0;
        sub_end[0] = bvh->num_nodes;
        for (int level = 0; level < 4 && can_split; ++level) {
            int next_start[16], next_end[16], n_next = 0;
            for (int i = 0; i < n_sub; ++i) {
                int u = sub_start[i], ue = sub_end[i];
                int l = bvh->node_lr[(size_t)u * 2 + 0];
                int r = bvh->node_lr[(size_t)u * 2 + 1];
                if (l >= 0 && l == u + 1 && r > l && r < ue && n_next + 2 <= 16 && n_anc < 16) {
                    ancestors[n_anc++] = u;
                    next_start[n_next] = l; next_end[n_next] = r; n_next++;
                    next_start[n_next] = r; next_end[n_next] = ue; n_next++;
                } else if (l < 0 && n_next + 1 <= 16) {
                    next_start[n_next] = u; next_end[n_next] = ue; n_next++;
                } else {
                    can_split = 0;
                    break;
                }
            }
            if (can_split) {
                n_sub = n_next;
                for (int i = 0; i < n_sub; ++i) {
                    sub_start[i] = next_start[i];
                    sub_end[i] = next_end[i];
                }
            }
        }
        if (can_split && n_sub >= 2) {
            int fail = 0;
            int s_idx;
#pragma omp parallel for reduction(|:fail) schedule(dynamic, 1)
            for (s_idx = 0; s_idx < n_sub; ++s_idx) {
                int local_fail = 0;
                for (int n = sub_end[s_idx] - 1; n >= sub_start[s_idx]; --n) {
                    if (!nedo_bvh_refit_node(bvh, n, prev_verts, curr_verts, num_verts, tris, num_tris, use_prev)) {
                        local_fail = 1;
                        break;
                    }
                }
                fail |= local_fail;
            }
            if (fail) return 0;
            for (int i = n_anc - 1; i >= 0; --i) {
                if (!nedo_bvh_refit_node(bvh, ancestors[i], prev_verts, curr_verts, num_verts, tris, num_tris, use_prev)) {
                    return 0;
                }
            }
            return 1;
        }
    }
#endif

    for (int n = bvh->num_nodes - 1; n >= 0; --n) {
        if (!nedo_bvh_refit_node(bvh, n, prev_verts, curr_verts, num_verts, tris, num_tris, use_prev)) {
            return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * Exact Triangle-Triangle Intersection Auditor (for penetration-free verification)
 * Checks whether a segment (p0, p1) strictly pierces triangle (a, b, c).
 * ========================================================================= */
static inline int nedo_seg_tri_intersect(
    const float p0[3], const float p1[3],
    const float a[3], const float b[3], const float c[3]
) {
    float dir[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
    float e1[3]  = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float e2[3]  = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float pvec[3] = {
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0]
    };
    float det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
    if (fabsf(det) < 1e-10f) return 0;
    float inv_det = 1.0f / det;
    float tvec[3] = { p0[0] - a[0], p0[1] - a[1], p0[2] - a[2] };
    float u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
    const float eps = 1e-6f;
    if (u < eps || u > 1.0f - eps) return 0;
    float qvec[3] = {
        tvec[1] * e1[2] - tvec[2] * e1[1],
        tvec[2] * e1[0] - tvec[0] * e1[2],
        tvec[0] * e1[1] - tvec[1] * e1[0]
    };
    float v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
    if (v < eps || u + v > 1.0f - eps) return 0;
    float t = (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * inv_det;
    return (t > eps && t < 1.0f - eps) ? 1 : 0;
}

static inline int nedo_tri_tri_intersect(
    const float a0[3], const float a1[3], const float a2[3],
    const float b0[3], const float b1[3], const float b2[3]
) {
    if (nedo_seg_tri_intersect(a0, a1, b0, b1, b2)) return 1;
    if (nedo_seg_tri_intersect(a1, a2, b0, b1, b2)) return 1;
    if (nedo_seg_tri_intersect(a2, a0, b0, b1, b2)) return 1;
    if (nedo_seg_tri_intersect(b0, b1, a0, a1, a2)) return 1;
    if (nedo_seg_tri_intersect(b1, b2, a0, a1, a2)) return 1;
    if (nedo_seg_tri_intersect(b2, b0, a0, a1, a2)) return 1;
    return 0;
}

/* Count exact intersecting non-adjacent triangle pairs inside a mesh using flat BVH */
static int nedo_count_self_intersections(
    const float *verts, int num_verts,
    const int32_t *faces, int num_faces
) {
    if (num_faces < 2) return 0;
    NedoFlatBVH bvh = {0};
    if (!nedo_bvh_build(verts, num_verts, faces, num_faces, &bvh)) return -1;

    int total = 0;
    int f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:total) schedule(dynamic, 32)
#endif
    for (f = 0; f < num_faces; ++f) {
        int i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
        const float *a0 = verts + (size_t)i0 * 3;
        const float *a1 = verts + (size_t)i1 * 3;
        const float *a2 = verts + (size_t)i2 * 3;
        float lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            float mn = a0[k] < a1[k] ? a0[k] : a1[k]; if (a2[k] < mn) mn = a2[k];
            float mx = a0[k] > a1[k] ? a0[k] : a1[k]; if (a2[k] > mx) mx = a2[k];
            lo[k] = mn - 1e-6f;
            hi[k] = mx + 1e-6f;
        }

        int stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            int node = stack[--top];
            const float *nlo = bvh.node_lo + node * 4;
            const float *nhi = bvh.node_hi + node * 4;
            if (hi[0] < nlo[0] || lo[0] > nhi[0] ||
                hi[1] < nlo[1] || lo[1] > nhi[1] ||
                hi[2] < nlo[2] || lo[2] > nhi[2]) {
                continue;
            }
            int l = bvh.node_lr[node * 2 + 0];
            int r = bvh.node_lr[node * 2 + 1];
            if (l >= 0) {
                stack[top++] = r;
                stack[top++] = l;
            } else {
                int s = ~l;
                for (int j = s; j < r; ++j) {
                    int g = bvh.tri_order[j];
                    if (g <= f) continue;
                    int j0 = faces[g * 3 + 0], j1 = faces[g * 3 + 1], j2 = faces[g * 3 + 2];
                    if (j0 == i0 || j0 == i1 || j0 == i2 ||
                        j1 == i0 || j1 == i1 || j1 == i2 ||
                        j2 == i0 || j2 == i1 || j2 == i2) {
                        continue; /* share a vertex */
                    }
                    const float *b0 = verts + (size_t)j0 * 3;
                    const float *b1 = verts + (size_t)j1 * 3;
                    const float *b2 = verts + (size_t)j2 * 3;
                    if (nedo_tri_tri_intersect(a0, a1, a2, b0, b1, b2)) {
                        total++;
                    }
                }
            }
        }
    }

    nedo_bvh_free(&bvh);
    return total;
}

#endif /* NEDO_BVH_H */
