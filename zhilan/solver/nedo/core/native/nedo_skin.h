/* GPU contact probes for the skinned surface. Keep topology resident per mesh_id
 * between frames. The dynamic affine offset includes the current armature pose. */
#ifndef NEDO_SKIN_H
#define NEDO_SKIN_H

typedef struct {
    uint64_t token;
    int V, R, M, dynamic;
    int active, valid;
    cl_mem ids, weights, bias, spans, ring, ends, mix;
    size_t cap_ids, cap_weights, cap_bias, cap_spans, cap_ring, cap_ends, cap_mix;
    cl_mem pts, off, eff;
    size_t cap_pts, cap_off, cap_eff;
} NedoSkinShell;

typedef struct {
    uint64_t mesh_id;
    uint64_t last_used;
    int N, M, stride, refs;
    cl_mem ids, weights, bias, ptr, slots, old, delta, pts, disp, normals;
    size_t cap_ids, cap_weights, cap_bias, cap_ptr, cap_slots;
    size_t cap_old, cap_delta, cap_pts, cap_disp, cap_normals;
    NedoSkinShell shell;
} NedoSkin;

#define NEDO_OCL_SKIN_SLOTS_INIT 8
#define NEDO_OCL_SKIN_SLOTS_MAX  4096

static NedoSkin *g_skins = NULL;
static int g_skin_cap = 0;
static uint64_t g_skin_tick = 0;

static void ocl_shell_release_buffers(NedoSkinShell *h) {
    if (!h) return;
    ocl_release_cl_buf(&h->ids,     &h->cap_ids);
    ocl_release_cl_buf(&h->weights, &h->cap_weights);
    ocl_release_cl_buf(&h->bias,    &h->cap_bias);
    ocl_release_cl_buf(&h->spans,   &h->cap_spans);
    ocl_release_cl_buf(&h->ring,    &h->cap_ring);
    ocl_release_cl_buf(&h->ends,    &h->cap_ends);
    ocl_release_cl_buf(&h->mix,     &h->cap_mix);
    ocl_release_cl_buf(&h->pts,     &h->cap_pts);
    ocl_release_cl_buf(&h->off,     &h->cap_off);
    ocl_release_cl_buf(&h->eff,     &h->cap_eff);
}

static void ocl_skin_release_buffers(NedoSkin *s) {
    if (!s) return;
    ocl_release_cl_buf(&s->ids,     &s->cap_ids);
    ocl_release_cl_buf(&s->weights, &s->cap_weights);
    ocl_release_cl_buf(&s->bias,    &s->cap_bias);
    ocl_release_cl_buf(&s->ptr,     &s->cap_ptr);
    ocl_release_cl_buf(&s->slots,   &s->cap_slots);
    ocl_release_cl_buf(&s->old,     &s->cap_old);
    ocl_release_cl_buf(&s->delta,   &s->cap_delta);
    ocl_release_cl_buf(&s->pts,     &s->cap_pts);
    ocl_release_cl_buf(&s->disp,    &s->cap_disp);
    ocl_release_cl_buf(&s->normals, &s->cap_normals);
    ocl_shell_release_buffers(&s->shell);
}

static NedoSkin *ocl_skin_find(uint64_t mesh_id) {
    if (!mesh_id || !g_skins) return NULL;
    for (int i = 0; i < g_skin_cap; ++i) {
        if (g_skins[i].mesh_id == mesh_id) {
            g_skins[i].last_used = ++g_skin_tick;
            return &g_skins[i];
        }
    }
    return NULL;
}

static int ocl_skin_release_mesh(uint64_t mesh_id, int already_synced) {
    if (!mesh_id || !g_skins) return 0;
    int released = 0;
    for (int i = 0; i < g_skin_cap; ++i) {
        if (g_skins[i].mesh_id == mesh_id) {
            if (!already_synced && !released && g_ocl.available && g_ocl.queue && g_ocl.clFinish) {
                g_ocl.clFinish(g_ocl.queue);
            }
            ocl_skin_release_buffers(&g_skins[i]);
            memset(&g_skins[i], 0, sizeof(NedoSkin));
            released = 1;
        }
    }
    return released;
}

static NedoSkin *ocl_skin_acquire(uint64_t mesh_id) {
    if (!g_skins) {
        g_skins = (NedoSkin *)calloc(NEDO_OCL_SKIN_SLOTS_INIT, sizeof(NedoSkin));
        if (!g_skins) return NULL;
        g_skin_cap = NEDO_OCL_SKIN_SLOTS_INIT;
    }
    int free_idx = -1, lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < g_skin_cap; ++i) {
        if (g_skins[i].mesh_id == mesh_id) {
            return &g_skins[i];
        }
        if (g_skins[i].mesh_id == 0) {
            if (free_idx < 0) free_idx = i;
        } else if (g_skins[i].last_used < lru_tick) {
            lru_tick = g_skins[i].last_used;
            lru_idx = i;
        }
    }
    if (free_idx >= 0) return &g_skins[free_idx];
    if (g_skin_cap < NEDO_OCL_SKIN_SLOTS_MAX) {
        int new_cap = g_skin_cap * 2;
        if (new_cap > NEDO_OCL_SKIN_SLOTS_MAX) new_cap = NEDO_OCL_SKIN_SLOTS_MAX;
        NedoSkin *grown = (NedoSkin *)realloc(g_skins, (size_t)new_cap * sizeof(NedoSkin));
        if (grown) {
            memset(grown + g_skin_cap, 0, (size_t)(new_cap - g_skin_cap) * sizeof(NedoSkin));
            int idx = g_skin_cap;
            g_skins = grown;
            g_skin_cap = new_cap;
            return &g_skins[idx];
        }
    }
    if (g_ocl.available && g_ocl.queue && g_ocl.clFinish) {
        g_ocl.clFinish(g_ocl.queue);
    }
    g_skins[lru_idx].mesh_id = 0;
    g_skins[lru_idx].shell.active = 0;
    g_skins[lru_idx].shell.valid = 0;
    return &g_skins[lru_idx];
}

NEDO_EXPORT void nedo_surface_points(int count, int stride, const int32_t *ids, const float *weights,
    const float *bias, const float *pos, float *out) {
    for (int i = 0; i < count; ++i) {
        float x=bias[i*4], y=bias[i*4+1], z=bias[i*4+2];
        for (int j=0; j<stride; ++j) {
            const int slot = i*stride+j;
            const float w = weights[slot];
            const float *p = pos + (size_t)ids[slot]*3;
            x+=w*p[0]; y+=w*p[1]; z+=w*p[2];
        }
        out[i*3]=x; out[i*3+1]=y; out[i*3+2]=z;
    }
}

NEDO_EXPORT int nedo_gpu_set_surface(uint64_t mesh_id, int N, int M, int refs, int dynamic, int stride,
    const int32_t *ids, const float *weights, const float *bias, const int32_t *ptr, const int32_t *slots) {
    if (!mesh_id || M <= 0 || N <= 0 || refs <= 0 || !nedo_ocl_init()) return -1;
    NedoSkin *s = ocl_skin_acquire(mesh_id);
    if (!s) return -1;
    int new_mesh = s->mesh_id != mesh_id;
    int rebind = new_mesh || s->N != N || s->M != M || s->stride != stride || s->refs != refs;
    s->mesh_id = 0;
    size_t vec = (size_t)M * 4 * sizeof(float);
    if (rebind) {
        if (!ocl_upload_static(&s->ids, &s->cap_ids, ids, (size_t)M * stride * sizeof(int32_t)) ||
            !ocl_upload_static(&s->weights, &s->cap_weights, weights, (size_t)M * stride * sizeof(float)) ||
            !ocl_upload_static(&s->ptr, &s->cap_ptr, ptr, (size_t)(N+1)*sizeof(int32_t)) ||
            !ocl_upload_static(&s->slots, &s->cap_slots, slots, (size_t)refs*sizeof(int32_t))) goto fail;
        size_t xyz = (size_t)M * 3 * sizeof(float);
        if (!ocl_ensure_buf(&s->old, &s->cap_old, xyz, CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&s->delta, &s->cap_delta, vec, CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&s->pts, &s->cap_pts, xyz, CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&s->disp, &s->cap_disp, xyz, CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&s->normals, &s->cap_normals, xyz, CL_MEM_READ_WRITE)) goto fail;
    }
    /* The caller may release the NumPy arrays on return. The last blocking
     * write also fences all earlier rebind writes on this in-order queue. */
    if ((rebind || dynamic) && (!bias || !ocl_upload_ro(&s->bias, &s->cap_bias, bias, vec, CL_TRUE))) goto fail;
    s->mesh_id = mesh_id;
    s->last_used = ++g_skin_tick;
    s->N = N;
    s->M = M;
    s->stride = stride;
    s->refs = refs;
    s->shell.active = 0;
    if (new_mesh) s->shell.valid = 0;
    return 0;
fail:
    g_ocl.clFinish(g_ocl.queue);
    return -1;
}

NEDO_EXPORT int nedo_gpu_set_shell(uint64_t mesh_id, uint64_t token, int V, int R, int dynamic,
    const int32_t *ids, const float *weights, const float *bias, const int32_t *spans,
    const int32_t *ring, const int32_t *ends, const float *mix) {
    if (!mesh_id || !token || V <= 0 || R <= 0 || !nedo_ocl_init()) return -1;
    NedoSkin *s = ocl_skin_find(mesh_id);
    if (!s || s->mesh_id != mesh_id || s->M <= 0) return -1;
    NedoSkinShell *h = &s->shell;
    int M = s->M;
    int rebind = !h->valid || h->token != token || h->V != V || h->R != R || h->M != M;
    h->active = 0;
    if (rebind) {
        h->valid = 0;
        if (!ids || !weights || !bias || !spans || !ring || !ends || !mix) goto fail;
        if (!ocl_upload_static(&h->ids, &h->cap_ids, ids, (size_t)V * 16) ||
            !ocl_upload_static(&h->weights, &h->cap_weights, weights, (size_t)V * 16) ||
            !ocl_upload_static(&h->spans, &h->cap_spans, spans, (size_t)V * 16) ||
            !ocl_upload_static(&h->ring, &h->cap_ring, ring, (size_t)R * 8) ||
            !ocl_upload_static(&h->ends, &h->cap_ends, ends, (size_t)M * 8) ||
            !ocl_upload_static(&h->mix, &h->cap_mix, mix, (size_t)M * sizeof(float))) goto fail;
        if (!ocl_ensure_buf(&h->pts, &h->cap_pts, (size_t)V * 3 * sizeof(float), CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&h->off, &h->cap_off, (size_t)V * 4 * sizeof(float), CL_MEM_READ_WRITE) ||
            !ocl_ensure_buf(&h->eff, &h->cap_eff, (size_t)M * 4 * sizeof(float), CL_MEM_READ_WRITE)) goto fail;
    }
    if ((rebind || dynamic) && (!bias || !ocl_upload_ro(&h->bias, &h->cap_bias, bias, (size_t)V * 16, CL_TRUE))) goto fail;
    h->token = token;
    h->V = V;
    h->R = R;
    h->M = M;
    h->dynamic = dynamic ? 1 : 0;
    h->valid = 1;
    h->active = 1;
    s->last_used = ++g_skin_tick;
    return 0;
fail:
    g_ocl.clFinish(g_ocl.queue);
    return -1;
}

static cl_int ocl_enqueue_skin_shell(NedoSkin *s, cl_mem positions) {
    NedoSkinShell *h = &s->shell;
    size_t local = 128;
    size_t verts = ocl_round_up((size_t)h->V, local);
    int stride = 4;
    cl_int err = CL_SUCCESS;
    cl_kernel k = g_ocl.k_skin_points;
#define SHELL_ARG(i, x) err |= g_ocl.clSetKernelArg(k, i, sizeof(x), &(x))
    SHELL_ARG(0, h->V); SHELL_ARG(1, h->ids); SHELL_ARG(2, h->weights);
    SHELL_ARG(3, h->bias); SHELL_ARG(4, positions); SHELL_ARG(5, h->pts);
    SHELL_ARG(6, stride);
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &verts, &local, 0, NULL, NULL);
    k = g_ocl.k_skin_shell_offset;
    SHELL_ARG(0, h->V); SHELL_ARG(1, h->pts); SHELL_ARG(2, h->spans);
    SHELL_ARG(3, h->ring); SHELL_ARG(4, h->bias); SHELL_ARG(5, h->off);
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &verts, &local, 0, NULL, NULL);
    k = g_ocl.k_skin_shell_bias;
    size_t probes = ocl_round_up((size_t)s->M, local);
    SHELL_ARG(0, s->M); SHELL_ARG(1, s->bias); SHELL_ARG(2, h->ends);
    SHELL_ARG(3, h->mix); SHELL_ARG(4, h->off); SHELL_ARG(5, h->eff);
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &probes, &local, 0, NULL, NULL);
#undef SHELL_ARG
    return err;
}

static cl_int ocl_project_surface(NedoSkin *s, cl_mem positions, cl_mem candidate, float alpha, float inv_steps,
                                 float cull, float radius, float stiffness, float friction) {
    size_t local = 128;
    size_t samples = ocl_round_up((size_t)s->M, local), nodes = ocl_round_up((size_t)s->N * 32, local);
    float gain = fminf(1.f, stiffness / 2000.f);
    cl_int err = CL_SUCCESS;
    int use_shell = s->shell.active && s->shell.valid && s->shell.M == s->M;
    if (use_shell) err |= ocl_enqueue_skin_shell(s, positions);
    cl_mem skin_bias = use_shell ? s->shell.eff : s->bias;
    cl_kernel k = g_ocl.k_skin_points;
#define SKIN_ARG(i, x) err |= g_ocl.clSetKernelArg(k, i, sizeof(x), &(x))
    SKIN_ARG(0, s->M); SKIN_ARG(1, s->ids); SKIN_ARG(2, s->weights);
    SKIN_ARG(3, skin_bias); SKIN_ARG(4, positions); SKIN_ARG(5, s->old);
    SKIN_ARG(6, s->stride);
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &samples, &local, 0, NULL, NULL);
    err |= ocl_enqueue_body_query_gpu(s->M, s->old, alpha, inv_steps, cull, radius,
                                       s->M, 1, s->pts, s->disp, s->normals);
    for (int pass=0; pass<2; ++pass) {
        k = g_ocl.k_skin_delta;
        SKIN_ARG(0, s->M); SKIN_ARG(1, s->ids); SKIN_ARG(2, s->weights);
        SKIN_ARG(3, skin_bias); SKIN_ARG(4, candidate); SKIN_ARG(5, s->old);
        SKIN_ARG(6, s->pts); SKIN_ARG(7, s->disp); SKIN_ARG(8, s->normals);
        SKIN_ARG(9, radius); SKIN_ARG(10, friction); SKIN_ARG(11, gain); SKIN_ARG(12, s->delta);
        SKIN_ARG(13, s->stride);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &samples, &local, 0, NULL, NULL);
        k = g_ocl.k_skin_apply;
        SKIN_ARG(0, s->N); SKIN_ARG(1, s->ptr); SKIN_ARG(2, s->slots);
        SKIN_ARG(3, s->weights); SKIN_ARG(4, s->delta); SKIN_ARG(5, candidate);
        SKIN_ARG(6, s->stride);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &nodes, &local, 0, NULL, NULL);
    }
#undef SKIN_ARG
    return err;
}
#endif
