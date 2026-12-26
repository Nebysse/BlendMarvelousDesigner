/*
 * nedo_rigid.h — 100% VRAM-Resident GPU Rigid Frame Solver (FP32 compute + FP64 anchor snap)
 *                + 40-SM Ampere Tensor Core W=192 Rigid Network
 */

NEDO_EXPORT int nedo_rigid_gpu_precision(void) {
    if (!nedo_ocl_init()) return 0;
    return g_ocl.use_tc ? 16 : 32;
}

NEDO_EXPORT int nedo_gpu_rigid_available(void) {
    return nedo_ocl_init() ? 1 : 0;
}

/* Persistent rigid network weights on GPU (uploaded once per process) */
typedef struct {
    int loaded;
    cl_mem b[24];
    size_t cap[24];
    cl_mem d_w18_T;
    size_t cap_w18_T;
} NedoOclRigidWeights;

static NedoOclRigidWeights g_ocl_rw = {0};

static int ocl_sync_rigid_weights(const float *const *weights, int need_count) {
    if (g_ocl_rw.loaded >= need_count && g_ocl_rw.b[0] != NULL) return 1;
    const int width = 192;
    const int inputs = g_ocl.use_tc ? 48 : 42;
    const size_t unit = g_ocl.use_tc ? sizeof(uint16_t) : sizeof(float);
    const size_t block = (size_t)width * unit;
    const size_t bias = (size_t)width * sizeof(float);
    size_t bytes[24] = {
        (size_t)inputs * block, bias, (size_t)width * block, bias, bias, bias,
        (size_t)width * block, bias, bias, bias,
        4u * (size_t)width * block, 4u * bias, 4u * (size_t)width * block, bias, bias, bias,
        (size_t)width * block, bias,
        6u * bias, 6u * sizeof(float),
        (size_t)width * bias, bias, 2u * bias, 2u * sizeof(float)
    };
    for (int slot = g_ocl_rw.loaded; slot < need_count; ++slot) {
        if (!ocl_ensure_buf(&g_ocl_rw.b[slot], &g_ocl_rw.cap[slot], bytes[slot], CL_MEM_READ_ONLY)) return 0;
        if (g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_rw.b[slot], CL_FALSE, 0, bytes[slot],
                                       weights[slot], 0, NULL, NULL) != CL_SUCCESS) {
            g_ocl.clFinish(g_ocl.queue);
            return 0;
        }
    }
    if (need_count >= 20 && !g_ocl_rw.d_w18_T) {
        float w18_T[6 * 192];
        const float *src = weights[18];
        for (int k = 0; k < 192; ++k) {
            for (int c = 0; c < 6; ++c) w18_T[c * 192 + k] = src[k * 6 + c];
        }
        if (!ocl_upload_static(&g_ocl_rw.d_w18_T, &g_ocl_rw.cap_w18_T, w18_T, sizeof(w18_T))) return 0;
        g_ocl.clFinish(g_ocl.queue);
    }
    if (need_count > g_ocl_rw.loaded) g_ocl_rw.loaded = need_count;
    return 1;
}

static cl_int ocl_enqueue_rigid_gemm_cond(
    int M, int N, int K, int links, cl_mem d_hit_count,
    cl_mem A, cl_mem B_T, cl_mem bias, cl_mem C, int act
) {
    cl_kernel k = g_ocl.k_rigid_gemm16_cond;
    cl_int err = CL_SUCCESS;
    err |= g_ocl.clSetKernelArg(k, 0, sizeof(int),    &M);
    err |= g_ocl.clSetKernelArg(k, 1, sizeof(int),    &N);
    err |= g_ocl.clSetKernelArg(k, 2, sizeof(int),    &K);
    err |= g_ocl.clSetKernelArg(k, 3, sizeof(int),    &links);
    err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &d_hit_count);
    err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &A);
    err |= g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &B_T);
    err |= g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &bias);
    err |= g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &C);
    err |= g_ocl.clSetKernelArg(k, 9, sizeof(int),    &act);
    size_t local[2] = {32, 1};
    size_t global[2] = {(size_t)(N / 16) * 32u, (size_t)(M + 15) / 16u};
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 2, NULL, global, local, 0, NULL, NULL);
    return err;
}

static cl_int ocl_enqueue_rigid_nn_fused(
    int count, int links, cl_mem d_hit_count,
    cl_mem d_rows, cl_mem d_neighbors,
    cl_mem d_feat_f16, cl_mem d_feat_f32,
    cl_mem d_hidden, cl_mem d_norm, cl_mem d_mid, cl_mem d_wide,
    cl_mem d_pool_acc, cl_mem d_dir_out
) {
    cl_mem *wb = g_ocl_rw.b;
    cl_int err = CL_SUCCESS;
    if (g_ocl.use_tc) {
        size_t lsz = 192, gsz = ((size_t)(count + 15) / 16u) * 192u;
        /* Stage 1: W0(48->192 SiLU) + W2(192->192) -> d_hidden + LN1 -> d_norm + zero pool_acc */
        {
            cl_kernel k = g_ocl.k_rigid_fused_encode_w192;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &count);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &links);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_feat_f16);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &wb[0]);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &wb[1]);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[2]);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[3]);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[4]);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[5]);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_hidden);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_norm);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &d_pool_acc);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        if (count <= 256) {
            /* High-occupancy 40-SM split-FFN path for small/medium body counts! */
            {
                cl_kernel k = g_ocl.k_rigid_fused_msg_w192;
                err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &count);
                err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &links);
                err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_hit_count);
                err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_rows);
                err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &d_neighbors);
                err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &d_norm);
                err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &d_hidden);
                err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[6]);
                err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[7]);
                err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[8]);
                err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &wb[9]);
                err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_mid);
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
            err |= ocl_enqueue_rigid_gemm_cond(count, 768, 192, links, d_hit_count, d_mid,  wb[10], wb[11], d_wide,   2);
            err |= ocl_enqueue_rigid_gemm_cond(count, 192, 768, links, d_hit_count, d_wide, wb[12], wb[13], d_hidden, 3);
            {
                cl_kernel k = g_ocl.k_rigid_fused_head_w192;
                err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &count);
                err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &links);
                err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_hit_count);
                err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_hidden);
                err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &wb[14]);
                err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &wb[15]);
                err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[16]);
                err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[17]);
                err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_rw.d_w18_T);
                err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[19]);
                err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_pool_acc);
                err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_dir_out);
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
        } else {
            /* Large-N mega-fused path (eliminates 768-ch DRAM traffic when >16 workgroups saturate GPU) */
            cl_kernel k = g_ocl.k_rigid_fused_update_w192;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &count);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &links);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_rows);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &d_neighbors);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &d_norm);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &d_hidden);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[6]);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[7]);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[8]);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &wb[9]);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &wb[10]);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &wb[11]);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &wb[12]);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &wb[13]);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &wb[14]);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &wb[15]);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &wb[16]);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &wb[17]);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &g_ocl_rw.d_w18_T);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &wb[19]);
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &d_pool_acc);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &d_dir_out);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        return err;
    }
    /* Portable FP32 GPU path */
    int width = 192;
    err |= ocl_enqueue_gemm(count, width, 42, d_feat_f32, wb[0], wb[1], d_norm, 1);
    err |= ocl_enqueue_gemm(count, width, width, d_norm, wb[2], wb[3], d_hidden, 0);
    err |= ocl_enqueue_layernorm(count, width, d_hidden, wb[4], wb[5], d_norm);
    {
        cl_kernel k = g_ocl.k_csr_mean;
        err |= g_ocl.clSetKernelArg(k, 0, sizeof(int),    &count);
        err |= g_ocl.clSetKernelArg(k, 1, sizeof(int),    &width);
        err |= g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &d_rows);
        err |= g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &d_neighbors);
        err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &d_norm);
        err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &d_mid);
        size_t lsz = 256, gsz = ocl_round_up((size_t)count * (size_t)width, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    err |= ocl_enqueue_gemm(count, width, width, d_mid, wb[6], wb[7], d_hidden, 3);
    err |= ocl_enqueue_layernorm(count, width, d_hidden, wb[8], wb[9], d_norm);
    err |= ocl_enqueue_gemm(count, width * 4, width, d_norm, wb[10], wb[11], d_wide, 2);
    err |= ocl_enqueue_gemm(count, width, width * 4, d_wide, wb[12], wb[13], d_hidden, 3);
    err |= ocl_enqueue_layernorm(count, width, d_hidden, wb[14], wb[15], d_norm);
    err |= ocl_enqueue_gemm(count, width, width, d_norm, wb[16], wb[17], d_mid, 1);
    {
        cl_kernel k = g_ocl.k_rigid_pool_dir_f32;
        err |= g_ocl.clSetKernelArg(k, 0, sizeof(int),    &count);
        err |= g_ocl.clSetKernelArg(k, 1, sizeof(int),    &links);
        err |= g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &d_hit_count);
        err |= g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &d_norm);
        err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &d_mid);
        err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &wb[18]);
        err |= g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &wb[19]);
        err |= g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &d_pool_acc);
        err |= g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &d_dir_out);
        size_t lsz = 64, gsz = ocl_round_up(192u + (size_t)count * 6u, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    return err;
}

static int rigid_opencl(
    int count, const int32_t *rows, const int32_t *neighbors, const float *const *weights,
    const void *features, void *result, int compact, int refresh
) {
    enum { ROWS = 0, LINKS, INPUT, HIDDEN, NORM, MID, WIDE, POOL, DIR, DUMMY_HIT, SLOTS };
    static cl_mem buffers[SLOTS] = {0};
    static size_t capacity[SLOTS] = {0};
    int width = 192;
    int inputs = g_ocl.use_tc ? 48 : 42;
    size_t unit = g_ocl.use_tc ? sizeof(uint16_t) : sizeof(float);
    size_t block = (size_t)width * unit;
    int need_w = compact ? 20 : 18;
    if (!ocl_sync_rigid_weights(weights, need_w)) return -1;

    size_t bytes[SLOTS] = {
        (size_t)(count + 1) * sizeof(int32_t), (size_t)rows[count] * sizeof(int32_t),
        (size_t)count * (size_t)inputs * unit,
        (size_t)count * block, (size_t)count * block, (size_t)count * block,
        4u * (size_t)count * block, 192u * sizeof(float),
        (size_t)count * 6u * sizeof(float), 64u
    };
    for (int slot = 0; slot < SLOTS; ++slot) {
        if (!ocl_ensure_buf(&buffers[slot], &capacity[slot], bytes[slot], CL_MEM_READ_WRITE)) return -1;
    }
    cl_int err = CL_SUCCESS;
    if (refresh) {
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, buffers[ROWS], CL_FALSE, 0, bytes[ROWS], rows, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, buffers[LINKS], CL_FALSE, 0, bytes[LINKS], neighbors, 0, NULL, NULL);
    }
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, buffers[INPUT], CL_FALSE, 0, bytes[INPUT], features, 0, NULL, NULL);
    if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return -1; }

    if (compact) {
        err |= ocl_enqueue_rigid_nn_fused(
            count, 1, buffers[DUMMY_HIT], buffers[ROWS], buffers[LINKS],
            buffers[INPUT], buffers[INPUT],
            buffers[HIDDEN], buffers[NORM], buffers[MID], buffers[WIDE],
            buffers[POOL], buffers[DIR]
        );
        float *out_f = (float *)result;
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, buffers[POOL], CL_FALSE, 0, 192u * sizeof(float), out_f, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, buffers[DIR],  CL_TRUE,  0, (size_t)count * 6u * sizeof(float), out_f + 192, 0, NULL, NULL);
        if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return err; }
        float inv_n = 1.0f / (float)count;
        for (int i = 0; i < 192; ++i) out_f[i] *= inv_n;
        return 0;
    }

    cl_mem *wb = g_ocl_rw.b;
    cl_mem hidden = buffers[HIDDEN], norm = buffers[NORM], mid = buffers[MID], wide = buffers[WIDE];
    err |= ocl_enqueue_rigid_gemm(count, width, inputs, buffers[INPUT], wb[0], wb[1], norm, 1);
    err |= ocl_enqueue_rigid_gemm(count, width, width, norm, wb[2], wb[3], hidden, 0);
    err |= ocl_enqueue_layernorm(count, width, hidden, wb[4], wb[5], norm);
    {
        cl_kernel kernel = g_ocl.k_csr_mean;
        err |= g_ocl.clSetKernelArg(kernel, 0, sizeof(int), &count);
        err |= g_ocl.clSetKernelArg(kernel, 1, sizeof(int), &width);
        err |= g_ocl.clSetKernelArg(kernel, 2, sizeof(cl_mem), &buffers[ROWS]);
        err |= g_ocl.clSetKernelArg(kernel, 3, sizeof(cl_mem), &buffers[LINKS]);
        err |= g_ocl.clSetKernelArg(kernel, 4, sizeof(cl_mem), &norm);
        err |= g_ocl.clSetKernelArg(kernel, 5, sizeof(cl_mem), &mid);
        size_t local = 256, global = ocl_round_up((size_t)count * (size_t)width, local);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL);
    }
    err |= ocl_enqueue_rigid_gemm(count, width, width, mid, wb[6], wb[7], hidden, 3);
    err |= ocl_enqueue_layernorm(count, width, hidden, wb[8], wb[9], norm);
    err |= ocl_enqueue_rigid_gemm(count, width * 4, width, norm, wb[10], wb[11], wide, 2);
    err |= ocl_enqueue_rigid_gemm(count, width, width * 4, wide, wb[12], wb[13], hidden, 3);
    err |= ocl_enqueue_layernorm(count, width, hidden, wb[14], wb[15], norm);
    err |= ocl_enqueue_rigid_gemm(count, width, width, norm, wb[16], wb[17], mid, 1);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, norm, CL_FALSE, 0, (size_t)count * block, result, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, mid,  CL_TRUE,  0, (size_t)count * block, (char *)result + (size_t)count * block, 0, NULL, NULL);
    if (err) g_ocl.clFinish(g_ocl.queue);
    return err;
}

NEDO_EXPORT int nedo_rigid_encode(
    int count, int precision, const int32_t *rows, const int32_t *neighbors,
    const float *const *weights, const float *features, float *result
) {
    if (count <= 0) return -1;
    if (!precision || nedo_rigid_gpu_precision() != precision) return -1;
    return rigid_opencl(count, rows, neighbors, weights, features, result, 0, 1);
}

/* =========================================================================
 * Persistent 100% VRAM-Resident Rigid World Solver (1 sync per entire frame!)
 * ========================================================================= */
#define NEDO_RIGID_WORLD_SLOTS 8

typedef struct {
    uint64_t world_id;
    uint64_t geom_version;
    uint64_t param_version;
    uint64_t state_version;
    uint64_t last_used;
    int count, links;
    int num_rope_spans; /* negative = sequential fallback */
    int num_joint_spans;
    int has_active_pairs;
    int has_free_bodies;
    int max_hits;

    /* Persistent simulation state (FP32 in VRAM for full consumer GPU throughput) */
    cl_mem d_pos;       size_t cap_pos;
    cl_mem d_rot;       size_t cap_rot;
    cl_mem d_vel;       size_t cap_vel;
    cl_mem d_omega;     size_t cap_omega;
    cl_mem d_history;   size_t cap_history;
    cl_mem d_log_scale; size_t cap_log_scale;

    /* Final-substep FP64 export + cancellation-free FP64 position/velocity integration */
    cl_mem d_pos_d;     size_t cap_pos_d;
    cl_mem d_rot_d;     size_t cap_rot_d;
    cl_mem d_vel_d;     size_t cap_vel_d;
    cl_mem d_omega_d;   size_t cap_omega_d;
    cl_mem d_gpos_d;    size_t cap_gpos_d;
    cl_mem d_anchors_d; size_t cap_anchors_d;

    /* Parameters & static topology (FP32 in VRAM) */
    cl_mem d_materials; size_t cap_materials;
    cl_mem d_bparams;   size_t cap_bparams;
    cl_mem d_links;     size_t cap_links;
    cl_mem d_joints;    size_t cap_joints;
    cl_mem d_is_child;  size_t cap_is_child;
    cl_mem d_in_joint;  size_t cap_in_joint;
    cl_mem d_rope_spans;  size_t cap_rope_spans;
    cl_mem d_joint_spans; size_t cap_joint_spans;
    cl_mem d_slices;    size_t cap_slices;
    cl_mem d_points;    size_t cap_points;
    cl_mem d_normals;   size_t cap_normals;
    cl_mem d_edges;     size_t cap_edges;
    cl_mem d_skip;      size_t cap_skip;
    cl_mem d_groups;    size_t cap_groups;
    cl_mem d_rows;      size_t cap_rows;
    cl_mem d_neighbors; size_t cap_neighbors;

    /* Per-frame kinematic target buffers (FP32 in VRAM) */
    cl_mem d_targets;   size_t cap_targets;
    cl_mem d_prev_tpos; size_t cap_prev_tpos;
    cl_mem d_prev_trot; size_t cap_prev_trot;
    cl_mem d_curr_tpos; size_t cap_curr_tpos;
    cl_mem d_curr_trot; size_t cap_curr_trot;

    /* Substep scratchpad (all VRAM-resident FP32) */
    cl_mem d_spos;      size_t cap_spos;
    cl_mem d_srot;      size_t cap_srot;
    cl_mem d_gpos;      size_t cap_gpos;
    cl_mem d_grot;      size_t cap_grot;
    cl_mem d_world_pts; size_t cap_world_pts;
    cl_mem d_aabb_lo;   size_t cap_aabb_lo;
    cl_mem d_aabb_hi;   size_t cap_aabb_hi;
    cl_mem d_island;    size_t cap_island;
    cl_mem d_anchored;  size_t cap_anchored;
    cl_mem d_drift;     size_t cap_drift;
    cl_mem d_tot_mass;  size_t cap_tot_mass;
    cl_mem d_grad;      size_t cap_grad;
    cl_mem d_motion;    size_t cap_motion;
    cl_mem d_grp_buf;   size_t cap_grp_buf;
    cl_mem d_rope_rows; size_t cap_rope_rows;
    cl_mem d_hit_count; size_t cap_hit_count;
    cl_mem d_hit_ids;   size_t cap_hit_ids;
    cl_mem d_hit_data;  size_t cap_hit_data;
    cl_mem d_inv_I;     size_t cap_inv_I;
    cl_mem d_pgs_acc;   size_t cap_pgs_acc;

    /* NN scratchpad */
    cl_mem d_feat_f16;  size_t cap_feat_f16;
    cl_mem d_feat_f32;  size_t cap_feat_f32;
    cl_mem d_hidden;    size_t cap_hidden;
    cl_mem d_norm;      size_t cap_norm;
    cl_mem d_mid;       size_t cap_mid;
    cl_mem d_wide;      size_t cap_wide;
    cl_mem d_pool_acc;  size_t cap_pool_acc;
    cl_mem d_dir_out;   size_t cap_dir_out;

    /* Persistent host float conversion scratch (zero per-frame malloc/free) */
    float *h_target_f;  size_t cap_h_target_f;
    float *h_conv_f;    size_t cap_h_conv_f;
} NedoOclRigidWorld;

static NedoOclRigidWorld g_ocl_rworlds[NEDO_RIGID_WORLD_SLOTS] = {0};
static uint64_t g_ocl_rw_tick = 0;

static float *ocl_ensure_host_f(float **ptr, size_t *cap, size_t count) {
    if (count < 64) count = 64;
    if (*ptr && *cap >= count) return *ptr;
    float *np = (float *)realloc(*ptr, count * sizeof(float));
    if (!np) return NULL;
    *ptr = np;
    *cap = count;
    return np;
}

static int ocl_upload_f64_as_f32(
    NedoOclRigidWorld *rw, cl_mem *mem, size_t *cap, cl_mem_flags flags,
    const double *src, size_t count
) {
    size_t bytes = (count > 0 ? count : 1u) * sizeof(float);
    if (!ocl_ensure_buf(mem, cap, bytes, flags)) return 0;
    if (count == 0 || !src) return 1;
    float *tmp = ocl_ensure_host_f(&rw->h_conv_f, &rw->cap_h_conv_f, count);
    if (!tmp) return 0;
    for (size_t i = 0; i < count; ++i) tmp[i] = (float)src[i];
    return g_ocl.clEnqueueWriteBuffer(g_ocl.queue, *mem, CL_TRUE, 0, count * sizeof(float), tmp, 0, NULL, NULL) == CL_SUCCESS;
}

static NedoOclRigidWorld *ocl_get_rigid_world(uint64_t world_id) {
    int free_idx = -1, lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < NEDO_RIGID_WORLD_SLOTS; ++i) {
        if (g_ocl_rworlds[i].world_id == world_id) {
            g_ocl_rworlds[i].last_used = ++g_ocl_rw_tick;
            return &g_ocl_rworlds[i];
        }
        if (g_ocl_rworlds[i].world_id == 0 && free_idx < 0) free_idx = i;
        if (g_ocl_rworlds[i].last_used < lru_tick) { lru_tick = g_ocl_rworlds[i].last_used; lru_idx = i; }
    }
    int idx = (free_idx >= 0) ? free_idx : lru_idx;
    g_ocl_rworlds[idx].world_id = 0;
    g_ocl_rworlds[idx].geom_version = 0;
    g_ocl_rworlds[idx].param_version = 0;
    g_ocl_rworlds[idx].state_version = 0;
    g_ocl_rworlds[idx].last_used = ++g_ocl_rw_tick;
    return &g_ocl_rworlds[idx];
}

typedef struct {
    uint64_t world_id;
    uint64_t geom_version;
    uint64_t param_version;
    uint64_t state_version;
    int32_t count, links, num_targets, substeps, iterations;
    int32_t grab_id, readback_full, _pad;
    double dt, gravity, ground, grab_strength;
    double grab_anchor[3];
    double grab_target[3];
    double *pos;
    double *rot;
    double *velocity;
    double *omega;
    double *history;
    double *log_scale;
    const double *materials;
    const double *body_params;
    const int32_t *links_buf;
    const double *joints_buf;
    const int32_t *slices;
    const double *points;
    const double *normals;
    const int32_t *edges;
    const int32_t *skip;
    const int32_t *groups;
    const int32_t *rows;
    const int32_t *neighbors;
    const float *const *weights;
    const int32_t *targets;
    const double *prev_tpos;
    const double *prev_trot;
    const double *curr_tpos;
    const double *curr_trot;
} RBGpuFrameInput;

static int ocl_rigid_build_spans(
    int count, int links, const int32_t *links_buf,
    int32_t *is_child, int32_t *in_joint, int32_t *rope_spans, int *out_n_rope,
    int32_t *joint_spans, int *out_n_joint
) {
    memset(is_child, 0, (size_t)count * sizeof(int32_t));
    memset(in_joint, 0, (size_t)count * sizeof(int32_t));
    for (int j = 0; j < links; ++j) {
        int par = links_buf[j * 4 + 0];
        int ch = links_buf[j * 4 + 1];
        if (par >= 0 && par < count) in_joint[par] = 1;
        /* Zero means root/free. Otherwise this is a one-based incoming link index. */
        if (ch >= 0 && ch < count) { is_child[ch] = j + 1; in_joint[ch] = 1; }
    }
    int n_rope = 0, rope_dep = 0;
    for (int begin = 0; begin < links;) {
        if (links_buf[begin * 4 + 2] != 3) { begin++; continue; }
        int end = begin + 1;
        while (end < links && links_buf[end * 4 + 2] == 3 &&
               links_buf[end * 4 + 0] == links_buf[(end - 1) * 4 + 1]) end++;
        if (is_child[links_buf[begin * 4 + 0]]) rope_dep = 1;
        rope_spans[n_rope * 2 + 0] = begin;
        rope_spans[n_rope * 2 + 1] = end;
        n_rope++;
        begin = end;
    }
    *out_n_rope = rope_dep ? -n_rope : n_rope;

    int n_j = 0, j_dep = 0;
    for (int begin = 0; begin < links;) {
        int end = begin + 1;
        while (end < links && links_buf[end * 4 + 0] == links_buf[(end - 1) * 4 + 1]) end++;
        if (is_child[links_buf[begin * 4 + 0]]) j_dep = 1;
        joint_spans[n_j * 2 + 0] = begin;
        joint_spans[n_j * 2 + 1] = end;
        n_j++;
        begin = end;
    }
    if (j_dep && links > 0) {
        joint_spans[0] = 0;
        joint_spans[1] = links;
        n_j = 1;
    }
    *out_n_joint = n_j;
    return 1;
}

/* v2 expects 22 doubles per joint, matching nedo_rigid_step_v3. */
NEDO_EXPORT int nedo_gpu_rigid_step_frame_v2(RBGpuFrameInput *in) {
    if (!in || in->count <= 0 || in->substeps <= 0 || in->iterations <= 0 || in->dt <= 0.0) return -1;
    if (!nedo_ocl_init()) return -1;
    if (!ocl_sync_rigid_weights(in->weights, 24)) return -1;

    int N = in->count, L = in->links, T = in->num_targets;
    NedoOclRigidWorld *rw = ocl_get_rigid_world(in->world_id);
    int max_hits = N * 16;
    if (max_hits < 256) max_hits = 256;

    size_t s_pos_f = (size_t)N * 3u * sizeof(float);
    size_t s_rot_f = (size_t)N * 9u * sizeof(float);
    size_t s_hist_f = (size_t)N * 36u * sizeof(float);
    size_t s_pos_d = (size_t)N * 3u * sizeof(double);
    size_t s_rot_d = (size_t)N * 9u * sizeof(double);
    int total_pts = in->slices[N * 4 + 0];
    int total_edges = in->slices[N * 4 + 1];
    int total_nrms = in->slices[N * 4 + 2];
    int total_skip = in->slices[N * 4 + 3];
    int total_nbrs = in->rows[N];

    /* Ensure all VRAM buffers (FP32 compute + optional FP64 final export) */
    if (!ocl_ensure_buf(&rw->d_pos,       &rw->cap_pos,       s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_rot,       &rw->cap_rot,       s_rot_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_vel,       &rw->cap_vel,       s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_omega,     &rw->cap_omega,     s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_history,   &rw->cap_history,   s_hist_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_log_scale, &rw->cap_log_scale, 2u * sizeof(float), CL_MEM_READ_WRITE)) return -1;

    if (!ocl_ensure_buf(&rw->d_pos_d,     &rw->cap_pos_d,     g_ocl.has_fp64 ? s_pos_d : 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_rot_d,     &rw->cap_rot_d,     g_ocl.has_fp64 ? s_rot_d : 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_vel_d,     &rw->cap_vel_d,     g_ocl.has_fp64 ? s_pos_d : 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_omega_d,   &rw->cap_omega_d,   g_ocl.has_fp64 ? s_pos_d : 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_gpos_d,    &rw->cap_gpos_d,    g_ocl.has_fp64 ? s_pos_d : 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_anchors_d, &rw->cap_anchors_d, g_ocl.has_fp64 ? (size_t)(L > 0 ? L : 1) * 6u * sizeof(double) : 64u, CL_MEM_READ_ONLY)) return -1;

    if (!ocl_ensure_buf(&rw->d_spos,      &rw->cap_spos,      s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_srot,      &rw->cap_srot,      s_rot_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_gpos,      &rw->cap_gpos,      s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_grot,      &rw->cap_grot,      s_rot_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_world_pts, &rw->cap_world_pts, (size_t)(total_pts > 0 ? total_pts : 1) * 3u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_aabb_lo,   &rw->cap_aabb_lo,   s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_aabb_hi,   &rw->cap_aabb_hi,   s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_island,    &rw->cap_island,    (size_t)N * sizeof(int32_t), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_anchored,  &rw->cap_anchored,  (size_t)N * sizeof(int32_t), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_drift,     &rw->cap_drift,     s_pos_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_tot_mass,  &rw->cap_tot_mass,  (size_t)N * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_grad,      &rw->cap_grad,      (size_t)N * 6u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_motion,    &rw->cap_motion,    (size_t)N * 6u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_grp_buf,   &rw->cap_grp_buf,   (size_t)N * 5u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_rope_rows, &rw->cap_rope_rows, (size_t)(L > 0 ? L : 1) * 27u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_hit_count, &rw->cap_hit_count, 64u, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_hit_ids,   &rw->cap_hit_ids,   (size_t)max_hits * 2u * sizeof(int32_t), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_hit_data,  &rw->cap_hit_data,  (size_t)max_hits * 16u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_inv_I,     &rw->cap_inv_I,     s_rot_f, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_pgs_acc,   &rw->cap_pgs_acc,   (size_t)max_hits * 18u * sizeof(float), CL_MEM_READ_WRITE)) return -1;

    size_t nn_unit = g_ocl.use_tc ? sizeof(uint16_t) : sizeof(float);
    size_t nn_block = 192u * nn_unit;
    if (!ocl_ensure_buf(&rw->d_feat_f16,  &rw->cap_feat_f16,  (size_t)N * 48u * sizeof(uint16_t), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_feat_f32,  &rw->cap_feat_f32,  g_ocl.use_tc ? 64u : (size_t)N * 42u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_hidden,    &rw->cap_hidden,    (size_t)N * nn_block, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_norm,      &rw->cap_norm,      (size_t)N * nn_block, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_mid,       &rw->cap_mid,       (size_t)N * nn_block, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_wide,      &rw->cap_wide,      (size_t)N * 4u * nn_block, CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_pool_acc,  &rw->cap_pool_acc,  192u * sizeof(float), CL_MEM_READ_WRITE)) return -1;
    if (!ocl_ensure_buf(&rw->d_dir_out,   &rw->cap_dir_out,   (size_t)N * 6u * sizeof(float), CL_MEM_READ_WRITE)) return -1;

    /* Upload static geometry ONLY when geom_version changes */
    if (rw->world_id != in->world_id || rw->geom_version != in->geom_version || rw->count != N || rw->links != L) {
        if (!ocl_upload_static(&rw->d_slices,    &rw->cap_slices,    in->slices,    (size_t)(N + 1) * 4u * sizeof(int32_t))) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_points,  &rw->cap_points,  CL_MEM_READ_ONLY, in->points,  (size_t)total_pts * 3u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_normals, &rw->cap_normals, CL_MEM_READ_ONLY, in->normals, (size_t)total_nrms * 3u)) return -1;
        if (!ocl_upload_static(&rw->d_edges,     &rw->cap_edges,     in->edges,     (size_t)total_edges * 2u * sizeof(int32_t))) return -1;
        if (!ocl_upload_static(&rw->d_skip,      &rw->cap_skip,      in->skip,      (size_t)total_skip * sizeof(int32_t))) return -1;
        if (!ocl_upload_static(&rw->d_groups,    &rw->cap_groups,    in->groups,    (size_t)N * sizeof(int32_t))) return -1;
        if (!ocl_upload_static(&rw->d_rows,      &rw->cap_rows,      in->rows,      (size_t)(N + 1) * sizeof(int32_t))) return -1;
        if (!ocl_upload_static(&rw->d_neighbors, &rw->cap_neighbors, in->neighbors, (size_t)total_nbrs * sizeof(int32_t))) return -1;
        int has_pairs = 0;
        if (N >= 2) {
            for (int i = 0; i < N - 1 && !has_pairs; ++i) {
                int free_i = in->materials[i * 7 + 0] > 0.0;
                int sk0 = in->slices[i * 4 + 3], sk1 = in->slices[(i + 1) * 4 + 3];
                for (int j = i + 1; j < N; ++j) {
                    if (!free_i && in->materials[j * 7 + 0] <= 0.0) continue;
                    int skipped = 0;
                    for (int k = sk0; k < sk1; ++k) if (in->skip[k] == j) { skipped = 1; break; }
                    if (!skipped) { has_pairs = 1; break; }
                }
            }
        }
        rw->has_active_pairs = has_pairs;
        rw->world_id = in->world_id;
        rw->geom_version = in->geom_version;
        rw->param_version = 0;
        rw->state_version = 0;
        rw->count = N;
        rw->links = L;
        rw->max_hits = max_hits;
    }

    /* Upload dynamic parameters & joint settings ONLY when param_version changes */
    if (rw->param_version != in->param_version || in->param_version == 0) {
        if (!ocl_upload_f64_as_f32(rw, &rw->d_materials, &rw->cap_materials, CL_MEM_READ_ONLY, in->materials,   (size_t)N * 7u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_bparams,   &rw->cap_bparams,   CL_MEM_READ_ONLY, in->body_params, (size_t)N * 3u)) return -1;
        if (!ocl_upload_static(&rw->d_links,             &rw->cap_links,     in->links_buf,    (size_t)L * 4u * sizeof(int32_t))) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_joints,    &rw->cap_joints,    CL_MEM_READ_ONLY, in->joints_buf,  (size_t)L * 22u)) return -1;
        if (g_ocl.has_fp64 && L > 0) {
            double *anc = (double *)malloc((size_t)L * 6u * sizeof(double));
            if (!anc) return -1;
            for (int j = 0; j < L; ++j) {
                for (int k = 0; k < 6; ++k) anc[j * 6 + k] = in->joints_buf[j * 22 + k];
            }
            int ok_a = (g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_anchors_d, CL_TRUE, 0,
                                                   (size_t)L * 6u * sizeof(double), anc, 0, NULL, NULL) == CL_SUCCESS);
            free(anc);
            if (!ok_a) return -1;
        }
        int32_t *is_ch = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        int32_t *in_j  = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        int32_t *rsp = (int32_t *)malloc((size_t)(L > 0 ? L : 1) * 2u * sizeof(int32_t));
        int32_t *jsp = (int32_t *)malloc((size_t)(L > 0 ? L : 1) * 2u * sizeof(int32_t));
        if (!is_ch || !in_j || !rsp || !jsp) { free(is_ch); free(in_j); free(rsp); free(jsp); return -1; }
        int nr = 0, nj = 0;
        ocl_rigid_build_spans(N, L, in->links_buf, is_ch, in_j, rsp, &nr, jsp, &nj);
        int has_free = 0;
        for (int i = 0; i < N; ++i) {
            if (!in_j[i] && in->materials[i * 7 + 0] > 0.0) { has_free = 1; break; }
        }
        int nr_abs = nr < 0 ? -nr : nr;
        int ok_s = ocl_upload_static(&rw->d_is_child, &rw->cap_is_child, is_ch, (size_t)N * sizeof(int32_t));
        ok_s &= ocl_upload_static(&rw->d_in_joint, &rw->cap_in_joint, in_j, (size_t)N * sizeof(int32_t));
        ok_s &= ocl_upload_static(&rw->d_rope_spans,  &rw->cap_rope_spans,  rsp, (size_t)(nr_abs > 0 ? nr_abs : 1) * 2u * sizeof(int32_t));
        ok_s &= ocl_upload_static(&rw->d_joint_spans, &rw->cap_joint_spans, jsp, (size_t)(nj > 0 ? nj : 1) * 2u * sizeof(int32_t));
        if (ok_s) g_ocl.clFinish(g_ocl.queue);
        free(is_ch); free(in_j); free(rsp); free(jsp);
        if (!ok_s) return -1;
        rw->num_rope_spans = nr;
        rw->num_joint_spans = nj;
        rw->has_free_bodies = has_free;
        rw->param_version = in->param_version;
    }

    cl_int err = CL_SUCCESS;
    /* Persistent VRAM state: upload ONLY when state_version changes (or stateless == 0) */
    if (in->state_version == 0 || rw->state_version != in->state_version) {
        if (!ocl_upload_f64_as_f32(rw, &rw->d_pos,       &rw->cap_pos,       CL_MEM_READ_WRITE, in->pos,       (size_t)N * 3u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_rot,       &rw->cap_rot,       CL_MEM_READ_WRITE, in->rot,       (size_t)N * 9u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_vel,       &rw->cap_vel,       CL_MEM_READ_WRITE, in->velocity,  (size_t)N * 3u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_omega,     &rw->cap_omega,     CL_MEM_READ_WRITE, in->omega,     (size_t)N * 3u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_history,   &rw->cap_history,   CL_MEM_READ_WRITE, in->history,   (size_t)N * 36u)) return -1;
        if (!ocl_upload_f64_as_f32(rw, &rw->d_log_scale, &rw->cap_log_scale, CL_MEM_READ_WRITE, in->log_scale, 2u)) return -1;
        if (g_ocl.has_fp64) {
            err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_pos_d, CL_FALSE, 0, s_pos_d, in->pos, 0, NULL, NULL);
            err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_vel_d, CL_FALSE, 0, s_pos_d, in->velocity, 0, NULL, NULL);
        }
        rw->state_version = in->state_version;
    }

    /* Upload per-frame kinematic start/end targets ONCE per frame (zero malloc, non-blocking!) */
    if (!ocl_ensure_buf(&rw->d_targets,   &rw->cap_targets,   (size_t)(T > 0 ? T : 1) * sizeof(int32_t), CL_MEM_READ_ONLY)) return -1;
    if (!ocl_ensure_buf(&rw->d_prev_tpos, &rw->cap_prev_tpos, (size_t)(T > 0 ? T : 1) * 3u * sizeof(float), CL_MEM_READ_ONLY)) return -1;
    if (!ocl_ensure_buf(&rw->d_prev_trot, &rw->cap_prev_trot, (size_t)(T > 0 ? T : 1) * 9u * sizeof(float), CL_MEM_READ_ONLY)) return -1;
    if (!ocl_ensure_buf(&rw->d_curr_tpos, &rw->cap_curr_tpos, (size_t)(T > 0 ? T : 1) * 3u * sizeof(float), CL_MEM_READ_ONLY)) return -1;
    if (!ocl_ensure_buf(&rw->d_curr_trot, &rw->cap_curr_trot, (size_t)(T > 0 ? T : 1) * 9u * sizeof(float), CL_MEM_READ_ONLY)) return -1;
    if (T > 0) {
        size_t t3 = (size_t)T * 3u, t9 = (size_t)T * 9u;
        float *ht = ocl_ensure_host_f(&rw->h_target_f, &rw->cap_h_target_f, (size_t)T * 24u);
        if (!ht) return -1;
        float *h_pp = ht;
        float *h_pr = h_pp + t3;
        float *h_cp = h_pr + t9;
        float *h_cr = h_cp + t3;
        for (size_t i = 0; i < t3; ++i) { h_pp[i] = (float)in->prev_tpos[i]; h_cp[i] = (float)in->curr_tpos[i]; }
        for (size_t i = 0; i < t9; ++i) { h_pr[i] = (float)in->prev_trot[i]; h_cr[i] = (float)in->curr_trot[i]; }
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_targets,   CL_FALSE, 0, (size_t)T * sizeof(int32_t), in->targets, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_prev_tpos, CL_FALSE, 0, t3 * sizeof(float), h_pp, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_prev_trot, CL_FALSE, 0, t9 * sizeof(float), h_pr, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_curr_tpos, CL_FALSE, 0, t3 * sizeof(float), h_cp, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, rw->d_curr_trot, CL_FALSE, 0, t9 * sizeof(float), h_cr, 0, NULL, NULL);
    }

    float dt_f = (float)in->dt, dt2_f = (float)(in->dt * in->dt), inv_dt2_f = (float)(1.0 / (in->dt * in->dt));
    float reb_thresh_f = fmaxf(0.08f, 20.0f * dt_f);
    float grav_f = (float)in->gravity, gnd_f = (float)in->ground;
    float gx_f = (float)in->grab_anchor[0], gy_f = (float)in->grab_anchor[1], gz_f = (float)in->grab_anchor[2];
    float tx_f = (float)in->grab_target[0], ty_f = (float)in->grab_target[1], tz_f = (float)in->grab_target[2];
    float gk_f = (float)in->grab_strength;
    int use_f16 = g_ocl.use_tc ? 1 : 0;
    cl_mem *wb = g_ocl_rw.b;

    /* Enqueue ALL substeps x ALL iterations into ONE zero-sync GPU command stream! */
    for (int s = 0; s < in->substeps; ++s) {
        float alpha_f = (float)((double)(s + 1) / (double)in->substeps);
        int is_last_substep = (s == in->substeps - 1) ? 1 : 0;

        /* 1. External forces + Predict + Kinematic SLERP + AABB + Ground Contacts */
        {
            cl_kernel k = g_ocl.k_rb_predict_collide_ground;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &T);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(float),  &dt_f);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(float),  &grav_f);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(float),  &gnd_f);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &alpha_f);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(int),    &in->grab_id);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(float),  &gx_f);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(float),  &gy_f);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(float),  &gz_f);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(float),  &tx_f);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(float),  &ty_f);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(float),  &tz_f);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(float),  &gk_f);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_pos);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_rot);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_vel);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_omega);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_spos);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_srot);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_gpos);
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_grot);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_materials);
            err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_bparams);
            err |= g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem), &rw->d_is_child);
            err |= g_ocl.clSetKernelArg(k, 25, sizeof(cl_mem), &rw->d_slices);
            err |= g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem), &rw->d_points);
            err |= g_ocl.clSetKernelArg(k, 27, sizeof(cl_mem), &rw->d_targets);
            err |= g_ocl.clSetKernelArg(k, 28, sizeof(cl_mem), &rw->d_prev_tpos);
            err |= g_ocl.clSetKernelArg(k, 29, sizeof(cl_mem), &rw->d_prev_trot);
            err |= g_ocl.clSetKernelArg(k, 30, sizeof(cl_mem), &rw->d_curr_tpos);
            err |= g_ocl.clSetKernelArg(k, 31, sizeof(cl_mem), &rw->d_curr_trot);
            err |= g_ocl.clSetKernelArg(k, 32, sizeof(cl_mem), &rw->d_world_pts);
            err |= g_ocl.clSetKernelArg(k, 33, sizeof(cl_mem), &rw->d_aabb_lo);
            err |= g_ocl.clSetKernelArg(k, 34, sizeof(cl_mem), &rw->d_aabb_hi);
            err |= g_ocl.clSetKernelArg(k, 35, sizeof(cl_mem), &rw->d_anchored);
            err |= g_ocl.clSetKernelArg(k, 36, sizeof(int),    &rw->max_hits);
            err |= g_ocl.clSetKernelArg(k, 37, sizeof(cl_mem), &rw->d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 38, sizeof(cl_mem), &rw->d_hit_ids);
            err |= g_ocl.clSetKernelArg(k, 39, sizeof(cl_mem), &rw->d_hit_data);
            if (g_ocl.has_fp64) {
                err |= g_ocl.clSetKernelArg(k, 40, sizeof(double), &in->dt);
                err |= g_ocl.clSetKernelArg(k, 41, sizeof(double), &in->gravity);
            } else {
                err |= g_ocl.clSetKernelArg(k, 40, sizeof(float),  &dt_f);
                err |= g_ocl.clSetKernelArg(k, 41, sizeof(float),  &grav_f);
            }
            err |= g_ocl.clSetKernelArg(k, 42, sizeof(cl_mem), &rw->d_pos_d);
            err |= g_ocl.clSetKernelArg(k, 43, sizeof(cl_mem), &rw->d_vel_d);
            err |= g_ocl.clSetKernelArg(k, 44, sizeof(cl_mem), &rw->d_gpos_d);
            err |= g_ocl.clSetKernelArg(k, 45, sizeof(cl_mem), &rw->d_links);
            err |= g_ocl.clSetKernelArg(k, 46, sizeof(cl_mem), &rw->d_joints);
            size_t lsz = 256, gsz = 256;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 2. Pairwise AABB + Exact SAT Narrowphase (skipped if all pairs excluded!) */
        if (rw->has_active_pairs) {
            cl_kernel k = g_ocl.k_rb_collide_pairs;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(float),  &reb_thresh_f);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &rw->d_pos);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &rw->d_rot);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &rw->d_vel);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &rw->d_omega);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &rw->d_spos);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &rw->d_srot);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &rw->d_materials);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &rw->d_slices);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_world_pts);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_normals);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_edges);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_skip);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_aabb_lo);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_aabb_hi);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_anchored);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(int),    &rw->max_hits);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_hit_ids);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_hit_data);
            size_t lsz = 64, gsz = (size_t)(N - 1) * 64u;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 3. Pure free rigid bodies (L == 0): Exact Split-Impulse PGS in 1 kernel (zero GNN overhead!) */
        if (L == 0) {
            cl_kernel k = g_ocl.k_rb_pgs_step;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &L);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &rw->max_hits);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &in->iterations);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(float),  &dt_f);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(int),    &is_last_substep);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &rw->d_pos);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &rw->d_rot);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &rw->d_vel);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &rw->d_omega);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_spos);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_srot);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_gpos);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_grot);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_log_scale);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_materials);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_in_joint);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_hit_ids);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_hit_data);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_inv_I);
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_pgs_acc);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_drift);
            err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_motion);
            err |= g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem), &rw->d_island);
            if (g_ocl.has_fp64) {
                err |= g_ocl.clSetKernelArg(k, 25, sizeof(double), &in->dt);
            } else {
                err |= g_ocl.clSetKernelArg(k, 25, sizeof(float),  &dt_f);
            }
            err |= g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem), &rw->d_pos_d);
            err |= g_ocl.clSetKernelArg(k, 27, sizeof(cl_mem), &rw->d_rot_d);
            err |= g_ocl.clSetKernelArg(k, 28, sizeof(cl_mem), &rw->d_vel_d);
            err |= g_ocl.clSetKernelArg(k, 29, sizeof(cl_mem), &rw->d_omega_d);
            err |= g_ocl.clSetKernelArg(k, 30, sizeof(cl_mem), &rw->d_gpos_d);
            size_t lsz = 128, gsz = 128;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            continue;
        }

        /* 3. Inner Neural Optimization Iterations for articulated bodies (zero CPU-GPU syncs!) */
        for (int it = 0; it < in->iterations; ++it) {
            /* 3a. Forces + Group RMS + Feature Pack */
            {
                cl_kernel k = g_ocl.k_rb_forces_features;
                err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
                err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &L);
                err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &rw->max_hits);
                err |= g_ocl.clSetKernelArg(k, 3,  sizeof(float),  &inv_dt2_f);
                err |= g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &use_f16);
                err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &rw->d_pos);
                err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &rw->d_rot);
                err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &rw->d_spos);
                err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &rw->d_srot);
                err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &rw->d_gpos);
                err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_grot);
                err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_history);
                err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_materials);
                err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_in_joint);
                err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_links);
                err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_joints);
                err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_groups);
                err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_hit_count);
                err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_hit_ids);
                err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_hit_data);
                err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_grad);
                err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_grp_buf);
                err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_feat_f16);
                err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_feat_f32);
                size_t lsz = 256, gsz = 256;
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
            /* 3b. 40-SM Ampere Tensor Core W=192 NN (split-FFN for N<=256, mega-fused for N>256) */
            err |= ocl_enqueue_rigid_nn_fused(
                N, L, rw->d_hit_count, rw->d_rows, rw->d_neighbors,
                rw->d_feat_f16, rw->d_feat_f32,
                rw->d_hidden, rw->d_norm, rw->d_mid, rw->d_wide,
                rw->d_pool_acc, rw->d_dir_out
            );
            /* 3c. Scale Head + Line-Search Curvature + Pose Update + History Shift */
            {
                cl_kernel k = g_ocl.k_rb_scale_update;
                err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
                err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &L);
                err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &rw->max_hits);
                err |= g_ocl.clSetKernelArg(k, 3,  sizeof(float),  &dt2_f);
                err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &rw->d_pool_acc);
                err |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &rw->d_dir_out);
                err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[20]);
                err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[21]);
                err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[22]);
                err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[23]);
                err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_log_scale);
                err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_spos);
                err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_srot);
                err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_history);
                err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_materials);
                err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_in_joint);
                err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_links);
                err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_joints);
                err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_groups);
                err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_hit_count);
                err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_hit_ids);
                err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_hit_data);
                err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_grad);
                err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_motion);
                err |= g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem), &rw->d_grp_buf);
                size_t lsz = 192, gsz = 192;
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
        }

        /* 3d. Mixed scene (L > 0 + free dynamic bodies): Split-Impulse PGS for non-jointed free bodies */
        if (rw->has_free_bodies) {
            cl_kernel k = g_ocl.k_rb_pgs_step;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &L);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &rw->max_hits);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &in->iterations);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(float),  &dt_f);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(int),    &is_last_substep);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &rw->d_pos);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &rw->d_rot);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &rw->d_vel);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &rw->d_omega);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_spos);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_srot);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_gpos);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_grot);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_log_scale);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_materials);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_in_joint);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_hit_ids);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_hit_data);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_inv_I);
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_pgs_acc);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_drift);
            err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_motion);
            err |= g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem), &rw->d_island);
            if (g_ocl.has_fp64) {
                err |= g_ocl.clSetKernelArg(k, 25, sizeof(double), &in->dt);
            } else {
                err |= g_ocl.clSetKernelArg(k, 25, sizeof(float),  &dt_f);
            }
            err |= g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem), &rw->d_pos_d);
            err |= g_ocl.clSetKernelArg(k, 27, sizeof(cl_mem), &rw->d_rot_d);
            err |= g_ocl.clSetKernelArg(k, 28, sizeof(cl_mem), &rw->d_vel_d);
            err |= g_ocl.clSetKernelArg(k, 29, sizeof(cl_mem), &rw->d_omega_d);
            err |= g_ocl.clSetKernelArg(k, 30, sizeof(cl_mem), &rw->d_gpos_d);
            size_t lsz = 128, gsz = 128;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 4. Finish Substep: Island Drift + Parallel Rope Tridiagonal + Joint Limits + Impact + FP64 Snap */
        {
            cl_kernel k = g_ocl.k_rb_finish;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &L);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &rw->max_hits);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(float),  &dt_f);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &is_last_substep);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(int),    &rw->num_rope_spans);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &rw->d_rope_spans);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(int),    &rw->num_joint_spans);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &rw->d_joint_spans);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &rw->d_pos);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &rw->d_rot);
            err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &rw->d_vel);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &rw->d_omega);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &rw->d_spos);
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &rw->d_srot);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &rw->d_gpos);
            err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &rw->d_history);
            err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &rw->d_log_scale);
            err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &rw->d_materials);
            err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &rw->d_in_joint);
            err |= g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &rw->d_links);
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &rw->d_joints);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &rw->d_hit_count);
            err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &rw->d_hit_ids);
            err |= g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem), &rw->d_hit_data);
            err |= g_ocl.clSetKernelArg(k, 25, sizeof(cl_mem), &rw->d_island);
            err |= g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem), &rw->d_anchored);
            err |= g_ocl.clSetKernelArg(k, 27, sizeof(cl_mem), &rw->d_drift);
            err |= g_ocl.clSetKernelArg(k, 28, sizeof(cl_mem), &rw->d_tot_mass);
            err |= g_ocl.clSetKernelArg(k, 29, sizeof(cl_mem), &rw->d_rope_rows);
            if (g_ocl.has_fp64) {
                err |= g_ocl.clSetKernelArg(k, 30, sizeof(double), &in->dt);
            } else {
                err |= g_ocl.clSetKernelArg(k, 30, sizeof(float),  &dt_f);
            }
            err |= g_ocl.clSetKernelArg(k, 31, sizeof(cl_mem), &rw->d_pos_d);
            err |= g_ocl.clSetKernelArg(k, 32, sizeof(cl_mem), &rw->d_rot_d);
            err |= g_ocl.clSetKernelArg(k, 33, sizeof(cl_mem), &rw->d_vel_d);
            err |= g_ocl.clSetKernelArg(k, 34, sizeof(cl_mem), &rw->d_omega_d);
            err |= g_ocl.clSetKernelArg(k, 35, sizeof(cl_mem), &rw->d_gpos_d);
            err |= g_ocl.clSetKernelArg(k, 36, sizeof(cl_mem), &rw->d_anchors_d);
            size_t lsz = 128, gsz = 128;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
    }

    /* SINGLE blocking readback at end of entire frame! */
    if (g_ocl.has_fp64) {
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_pos_d,   CL_FALSE, 0, s_pos_d, in->pos, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_rot_d,   CL_FALSE, 0, s_rot_d, in->rot, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_vel_d,   CL_FALSE, 0, s_pos_d, in->velocity, 0, NULL, NULL);
        if (in->readback_full) {
            size_t n_hist = (size_t)N * 36u;
            float *hc = ocl_ensure_host_f(&rw->h_conv_f, &rw->cap_h_conv_f, n_hist + 2u);
            if (!hc) return -1;
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_omega_d,   CL_FALSE, 0, s_pos_d, in->omega, 0, NULL, NULL);
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_history,   CL_FALSE, 0, s_hist_f, hc, 0, NULL, NULL);
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_log_scale, CL_TRUE,  0, 2u * sizeof(float), hc + n_hist, 0, NULL, NULL);
            if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return -1; }
            for (size_t i = 0; i < n_hist; ++i) in->history[i] = (double)hc[i];
            in->log_scale[0] = (double)hc[n_hist + 0];
            in->log_scale[1] = (double)hc[n_hist + 1];
        } else {
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_omega_d, CL_TRUE, 0, s_pos_d, in->omega, 0, NULL, NULL);
            if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return -1; }
        }
    } else {
        /* Portable fallback for OpenCL GPUs without cl_khr_fp64: read FP32, widen + FP64 anchor snap in C */
        size_t n3 = (size_t)N * 3u, n9 = (size_t)N * 9u, n36 = (size_t)N * 36u;
        size_t need = n3 * 3u + n9 + (in->readback_full ? (n36 + 2u) : 0u);
        float *hc = ocl_ensure_host_f(&rw->h_conv_f, &rw->cap_h_conv_f, need);
        if (!hc) return -1;
        float *fp = hc, *fr = fp + n3, *fv = fr + n9, *fw = fv + n3;
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_pos,   CL_FALSE, 0, s_pos_f, fp, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_rot,   CL_FALSE, 0, s_rot_f, fr, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_vel,   CL_FALSE, 0, s_pos_f, fv, 0, NULL, NULL);
        if (in->readback_full) {
            float *fh = fw + n3, *fls = fh + n36;
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_omega,     CL_FALSE, 0, s_pos_f, fw, 0, NULL, NULL);
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_history,   CL_FALSE, 0, s_hist_f, fh, 0, NULL, NULL);
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_log_scale, CL_TRUE,  0, 2u * sizeof(float), fls, 0, NULL, NULL);
            if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return -1; }
            for (size_t i = 0; i < n36; ++i) in->history[i] = (double)fh[i];
            in->log_scale[0] = (double)fls[0];
            in->log_scale[1] = (double)fls[1];
        } else {
            err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, rw->d_omega, CL_TRUE, 0, s_pos_f, fw, 0, NULL, NULL);
            if (err != CL_SUCCESS) { g_ocl.clFinish(g_ocl.queue); return -1; }
        }
        for (size_t i = 0; i < n3; ++i) { in->pos[i] = (double)fp[i]; in->velocity[i] = (double)fv[i]; in->omega[i] = (double)fw[i]; }
        for (size_t i = 0; i < n9; ++i) in->rot[i] = (double)fr[i];
        for (int j = 0; j < L; ++j) {
            int par = in->links_buf[j * 4 + 0], ch = in->links_buf[j * 4 + 1];
            const double *rp = in->rot + par * 9, *rc = in->rot + ch * 9, *jb = in->joints_buf + j * 22;
            if (jb[18] > 0.0) continue; /* k_rb_finish already bounded the elastic length. */
            for (int r = 0; r < 3; ++r) {
                double pa = rp[r * 3 + 0] * jb[0] + rp[r * 3 + 1] * jb[1] + rp[r * 3 + 2] * jb[2];
                double cb = rc[r * 3 + 0] * jb[3] + rc[r * 3 + 1] * jb[4] + rc[r * 3 + 2] * jb[5];
                in->pos[ch * 3 + r] = in->pos[par * 3 + r] + pa - cb;
            }
        }
    }

    /* Fast finiteness guard in C (avoids per-frame Python np.isfinite scans) */
    for (int i = 0; i < N * 3; ++i) if (!isfinite(in->pos[i])) return -2;
    for (int i = 0; i < N * 9; ++i) if (!isfinite(in->rot[i])) return -2;
    return 0;
}
