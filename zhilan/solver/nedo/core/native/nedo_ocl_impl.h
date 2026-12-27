/*
 * nedo_ocl_impl.h — Industrial-grade runtime OpenCL 1.2 + Mega-Fused Ampere Tensor Core GPU engine for NeDO.
 *
 * Architecture:
 *   - Automatic Ampere+ (SM >= 8.0) Mega-Fused W=96 FP16 Tensor Core network (15 layers -> 4 launches!)
 *   - General FP16 Tensor Core (arbitrary W <= 512) & portable OpenCL 1.2 FP32 fallback
 *   - Persistent per-mesh VRAM simulation state (zero per-frame state uploads, pos-only readback, cross-frame reuse_contacts)
 *   - Zero-sync GPU-driven self-collision broad-phase + Motion-AABB-culled paper-grade penetration-free DAT
 *   - GPU flat-BVH body collider traversal with smooth substep interpolation & barycentric moving-body friction
 *   - GPU aerodynamic wind, GPU sewing/stitching constraints, and smooth substep pin interpolation
 */
#ifndef NEDO_OCL_IMPL_H
#define NEDO_OCL_IMPL_H

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nedo_bvh.h"
#include "nedo_ocl_kernels.h"
#include "nedo_ocl_rigid_kernels.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define NEDO_CL_CALL __stdcall
#elif defined(__linux__)
#include <dlfcn.h>
#define NEDO_CL_CALL
#else
#define NEDO_CL_CALL
#endif

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_uint  cl_bool;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint  cl_device_info;
typedef cl_uint  cl_program_build_info;

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_mem;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_event;

#define CL_SUCCESS                             0
#define CL_FALSE                               0
#define CL_TRUE                                1
#define CL_DEVICE_TYPE_GPU                     (1ULL << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS            0x1002
#define CL_DEVICE_IMAGE_SUPPORT                0x1016
#define CL_DEVICE_NAME                         0x102B
#define CL_DEVICE_VENDOR                       0x102C
#define CL_DEVICE_EXTENSIONS                   0x1030
#define CL_DEVICE_HOST_UNIFIED_MEMORY          0x1035
#define CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV  0x4000
#define CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV  0x4001
#define CL_MEM_READ_WRITE                      (1ULL << 0)
#define CL_MEM_READ_ONLY                       (1ULL << 2)
#define CL_RGBA                                0x10B5
#define CL_FLOAT                               0x10DE
#define CL_MEM_OBJECT_IMAGE3D                  0x10F2
#define CL_PROGRAM_BUILD_LOG                   0x1183

typedef struct {
    cl_uint image_channel_order;
    cl_uint image_channel_data_type;
} cl_image_format;

typedef struct {
    cl_uint image_type;
    size_t  image_width;
    size_t  image_height;
    size_t  image_depth;
    size_t  image_array_size;
    size_t  image_row_pitch;
    size_t  image_slice_pitch;
    cl_uint num_mip_levels;
    cl_uint num_samples;
    cl_mem  buffer;
} cl_image_desc;

typedef cl_int (NEDO_CL_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (NEDO_CL_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (NEDO_CL_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *);
typedef cl_context (NEDO_CL_CALL *pfn_clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (NEDO_CL_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
typedef cl_program (NEDO_CL_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (NEDO_CL_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (NEDO_CL_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
typedef cl_kernel (NEDO_CL_CALL *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem (NEDO_CL_CALL *pfn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
typedef cl_mem (NEDO_CL_CALL *pfn_clCreateImage)(cl_context, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int *);
typedef cl_int (NEDO_CL_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (NEDO_CL_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (NEDO_CL_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (NEDO_CL_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (NEDO_CL_CALL *pfn_clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
typedef cl_int (NEDO_CL_CALL *pfn_clEnqueueCopyBufferToImage)(cl_command_queue, cl_mem, cl_mem, size_t, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (NEDO_CL_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (NEDO_CL_CALL *pfn_clFinish)(cl_command_queue);

typedef struct {
    int loaded;
    int available;
    int use_ptx;
    int use_tc;
    int use_img3d;
    int has_fp64;
    int has_i64_atomics;
    char device_name[256];
    char info_str[320];
    char last_error[512];

    pfn_clGetPlatformIDs           clGetPlatformIDs;
    pfn_clGetDeviceIDs             clGetDeviceIDs;
    pfn_clGetDeviceInfo            clGetDeviceInfo;
    pfn_clCreateContext            clCreateContext;
    pfn_clCreateCommandQueue       clCreateCommandQueue;
    pfn_clCreateProgramWithSource  clCreateProgramWithSource;
    pfn_clBuildProgram             clBuildProgram;
    pfn_clGetProgramBuildInfo      clGetProgramBuildInfo;
    pfn_clCreateKernel             clCreateKernel;
    pfn_clCreateBuffer             clCreateBuffer;
    pfn_clCreateImage              clCreateImage;
    pfn_clReleaseMemObject         clReleaseMemObject;
    pfn_clSetKernelArg             clSetKernelArg;
    pfn_clEnqueueWriteBuffer       clEnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer        clEnqueueReadBuffer;
    pfn_clEnqueueCopyBuffer        clEnqueueCopyBuffer;
    pfn_clEnqueueCopyBufferToImage clEnqueueCopyBufferToImage;
    pfn_clEnqueueNDRangeKernel     clEnqueueNDRangeKernel;
    pfn_clFinish                   clFinish;

    cl_device_id     device;
    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;
    cl_mem           d_sdf_img_dummy;

    /* Core physics, wind, stitch & collider kernels */
    cl_kernel k_predict_substep;
    cl_kernel k_frame_checkpoint;
    cl_kernel k_project_substep;
    cl_kernel k_commit_substep;
    cl_kernel k_vertex_grad;
    cl_kernel k_cloth_elastic_grad;
    cl_kernel k_tet_grad;
    cl_kernel k_body_bvh_query;
    cl_kernel k_bake_static_sdf;
    cl_kernel k_bvh_refit;
    cl_kernel k_skin_points, k_skin_delta, k_skin_apply;
    cl_kernel k_skin_shell_offset, k_skin_shell_bias;

    /* Zero-sync fused self-collision & Motion-AABB DAT kernels */
    cl_kernel k_body_aabb_build_mark;
    cl_kernel k_body_pair_bp;
    cl_kernel k_body_pair_np;
    cl_kernel k_sc_prep_clear;
    cl_kernel k_sc_insert_all;
    cl_kernel k_sc_detect_all;
    cl_kernel k_sc_contact_grad_all;
    cl_kernel k_dat_pred_prep;
    cl_kernel k_dat_init;
    cl_kernel k_propose_dat_init;
    cl_kernel k_dat_prim_bounds;
    cl_kernel k_dat_clip_all;
    cl_kernel k_dat_recover;
    cl_kernel k_dat_apply_pred;
    cl_kernel k_dat_apply_accept;

    /* Neural network kernels */
    cl_kernel k_grad_stats;
    cl_kernel k_feat_norm;
    cl_kernel k_gemm;
    cl_kernel k_gemm_n3;
    cl_kernel k_layer_norm;
    cl_kernel k_csr_mean;
    cl_kernel k_pool_part;
    cl_kernel k_pool_scale_final;
    cl_kernel k_rigid_output;
    cl_kernel k_rigid_gemm16;
    cl_kernel k_update_only;
    cl_kernel k_propose_step;
    cl_kernel k_accept_history;
    cl_kernel k_update_step;
    /* Mega-fused W=96 Ampere Tensor Core kernels */
    cl_kernel k_fused_encode_w96;
    cl_kernel k_fused_update_w96;
    /* Tiny-patch GPU FEM diagonal descent */
    cl_kernel k_tet_diag_descent;
    /* 100% VRAM-Resident Rigid Physics + Mega-Fused W=192 Rigid NN kernels */
    cl_kernel k_rb_predict_collide_ground;
    cl_kernel k_rb_collide_pairs;
    cl_kernel k_rb_forces_features;
    cl_kernel k_rb_scale_update;
    cl_kernel k_rb_finish;
    cl_kernel k_rb_pgs_step;
    cl_kernel k_rigid_gemm16_cond;
    cl_kernel k_rigid_fused_encode_w192;
    cl_kernel k_rigid_fused_msg_w192;
    cl_kernel k_rigid_fused_head_w192;
    cl_kernel k_rigid_fused_update_w192;
    cl_kernel k_rigid_pool_dir_f32;
} NedoOclRuntime;

static int ac9_dat_batches = 0;
NEDO_EXPORT int zhilan_gpu_abi(void){ return 4; }
NEDO_EXPORT void ac9_nedo_dat_batches(int n){ac9_dat_batches=n>0 && n<=6 ? n : 0;}
static NedoOclRuntime g_ocl = {0};

static inline uint16_t nedo_f32_to_f16_cpu(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant + 0x00001000u;
    if (r & 0x00800000u) {
        r = 0;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static int nedo_ocl_build_program(cl_device_id dev, const char *opts) {
    cl_int err = CL_SUCCESS;
    const char *srcs[17] = {
        NEDO_OCL_K1, NEDO_OCL_K2, NEDO_OCL_K3, NEDO_OCL_K4,
        NEDO_OCL_K5, NEDO_OCL_K6, NEDO_OCL_K7, NEDO_OCL_K8, NEDO_OCL_SKIN,
        NEDO_OCL_R1, NEDO_OCL_R2, NEDO_OCL_R3, NEDO_OCL_R4, NEDO_OCL_R5, NEDO_OCL_R6, NEDO_OCL_R7, NEDO_OCL_R8
    };
    size_t lens[17] = {
        strlen(NEDO_OCL_K1), strlen(NEDO_OCL_K2), strlen(NEDO_OCL_K3), strlen(NEDO_OCL_K4),
        strlen(NEDO_OCL_K5), strlen(NEDO_OCL_K6), strlen(NEDO_OCL_K7), strlen(NEDO_OCL_K8), strlen(NEDO_OCL_SKIN),
        strlen(NEDO_OCL_R1), strlen(NEDO_OCL_R2), strlen(NEDO_OCL_R3), strlen(NEDO_OCL_R4), strlen(NEDO_OCL_R5), strlen(NEDO_OCL_R6), strlen(NEDO_OCL_R7), strlen(NEDO_OCL_R8)
    };
    g_ocl.prog = g_ocl.clCreateProgramWithSource(g_ocl.ctx, 17, srcs, lens, &err);
    if (err != CL_SUCCESS || !g_ocl.prog) {
        snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "clCreateProgramWithSource failed (%d)", err);
        return 0;
    }
    err = g_ocl.clBuildProgram(g_ocl.prog, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        g_ocl.clGetProgramBuildInfo(g_ocl.prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        if (log_sz > 0) {
            size_t cap = log_sz < sizeof(g_ocl.last_error) - 1 ? log_sz : sizeof(g_ocl.last_error) - 1;
            g_ocl.clGetProgramBuildInfo(g_ocl.prog, dev, CL_PROGRAM_BUILD_LOG, cap, g_ocl.last_error, NULL);
            g_ocl.last_error[cap] = '\0';
        } else {
            snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "clBuildProgram failed (%d)", err);
        }
        return 0;
    }
    return 1;
}

static int nedo_ocl_init(void) {
    if (g_ocl.loaded) return g_ocl.available;
    g_ocl.loaded = 1;
    g_ocl.available = 0;

#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("OpenCL.dll");
    if (!lib) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "OpenCL.dll not found"); return 0; }
#define LOAD_OCL(fn) do { g_ocl.fn = (pfn_##fn)GetProcAddress(lib, #fn); if (!g_ocl.fn) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "Missing symbol: " #fn); return 0; } } while (0)
#elif defined(__linux__)
    void *lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!lib) lib = dlopen("libOpenCL.so", RTLD_LAZY);
    if (!lib) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "libOpenCL.so not found"); return 0; }
#define LOAD_OCL(fn) do { g_ocl.fn = (pfn_##fn)dlsym(lib, #fn); if (!g_ocl.fn) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "Missing symbol: " #fn); return 0; } } while (0)
#else
    snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "OpenCL unsupported on this OS");
    return 0;
#endif

    LOAD_OCL(clGetPlatformIDs);
    LOAD_OCL(clGetDeviceIDs);
    LOAD_OCL(clGetDeviceInfo);
    LOAD_OCL(clCreateContext);
    LOAD_OCL(clCreateCommandQueue);
    LOAD_OCL(clCreateProgramWithSource);
    LOAD_OCL(clBuildProgram);
    LOAD_OCL(clGetProgramBuildInfo);
    LOAD_OCL(clCreateKernel);
    LOAD_OCL(clCreateBuffer);
    LOAD_OCL(clReleaseMemObject);
    LOAD_OCL(clSetKernelArg);
    LOAD_OCL(clEnqueueWriteBuffer);
    LOAD_OCL(clEnqueueReadBuffer);
    LOAD_OCL(clEnqueueCopyBuffer);
    LOAD_OCL(clEnqueueNDRangeKernel);
    LOAD_OCL(clFinish);
#undef LOAD_OCL
#if defined(_WIN32)
    g_ocl.clCreateImage = (pfn_clCreateImage)GetProcAddress(lib, "clCreateImage");
    g_ocl.clEnqueueCopyBufferToImage = (pfn_clEnqueueCopyBufferToImage)GetProcAddress(lib, "clEnqueueCopyBufferToImage");
#elif defined(__linux__)
    g_ocl.clCreateImage = (pfn_clCreateImage)dlsym(lib, "clCreateImage");
    g_ocl.clEnqueueCopyBufferToImage = (pfn_clEnqueueCopyBufferToImage)dlsym(lib, "clEnqueueCopyBufferToImage");
#endif

    cl_uint num_plats = 0;
    if (g_ocl.clGetPlatformIDs(0, NULL, &num_plats) != CL_SUCCESS || num_plats == 0) {
        snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "No OpenCL platforms");
        return 0;
    }
    if (num_plats > 16) num_plats = 16;
    cl_platform_id plats[16];
    g_ocl.clGetPlatformIDs(num_plats, plats, NULL);

    cl_device_id best_dev = NULL;
    int best_score = -1;
    char best_name[256] = {0};
    int best_nv_major = 0;

    for (cl_uint p = 0; p < num_plats; ++p) {
        cl_uint num_devs = 0;
        if (g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devs) != CL_SUCCESS || num_devs == 0) continue;
        if (num_devs > 16) num_devs = 16;
        cl_device_id devs[16];
        g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, num_devs, devs, NULL);
        for (cl_uint d = 0; d < num_devs; ++d) {
            char dname[256] = {0}, dvendor[128] = {0};
            cl_uint cus = 1;
            cl_bool unified = CL_FALSE;
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_VENDOR, sizeof(dvendor) - 1, dvendor, NULL);
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL);

            int score = (int)cus * 10;
            if (!unified) score += 500;
            int nv_major = 0;
            if (strstr(dvendor, "NVIDIA") || strstr(dname, "RTX") || strstr(dname, "GTX") || strstr(dname, "GeForce")) {
                score += 1000;
                cl_uint maj = 0;
                if (g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV, sizeof(maj), &maj, NULL) == CL_SUCCESS) {
                    nv_major = (int)maj;
                }
            }
            if (score > best_score) {
                best_score = score;
                best_dev = devs[d];
                best_nv_major = nv_major;
                snprintf(best_name, sizeof(best_name), "%s", dname);
            }
        }
    }

    if (!best_dev) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "No OpenCL GPU found"); return 0; }

    cl_int err = CL_SUCCESS;
    g_ocl.device = best_dev;
    snprintf(g_ocl.device_name, sizeof(g_ocl.device_name), "%s", best_name);
    g_ocl.ctx = g_ocl.clCreateContext(NULL, 1, &best_dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_ocl.ctx) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "clCreateContext (%d)", err); return 0; }
    g_ocl.queue = g_ocl.clCreateCommandQueue(g_ocl.ctx, best_dev, 0, &err);
    if (err != CL_SUCCESS || !g_ocl.queue) { snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "clCreateCommandQueue (%d)", err); return 0; }

    char exts[4096] = {0};
    g_ocl.clGetDeviceInfo(best_dev, CL_DEVICE_EXTENSIONS, sizeof(exts) - 1, exts, NULL);
    int has_fp64 = (strstr(exts, "cl_khr_fp64") != NULL) ? 1 : 0;
    int has_i64a = (strstr(exts, "cl_khr_int64_base_atomics") != NULL) ? 1 : 0;
    cl_bool has_img = CL_FALSE;
    g_ocl.clGetDeviceInfo(best_dev, CL_DEVICE_IMAGE_SUPPORT, sizeof(has_img), &has_img, NULL);
    g_ocl.use_img3d = 0;
    if (has_img && g_ocl.clCreateImage && g_ocl.clEnqueueCopyBufferToImage) {
        cl_image_format fmt = { CL_RGBA, CL_FLOAT };
        cl_image_desc desc;
        memset(&desc, 0, sizeof(desc));
        desc.image_type = CL_MEM_OBJECT_IMAGE3D;
        desc.image_width = 1; desc.image_height = 1; desc.image_depth = 1;
        cl_int ierr = CL_SUCCESS;
        g_ocl.d_sdf_img_dummy = g_ocl.clCreateImage(g_ocl.ctx, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &ierr);
        if (ierr == CL_SUCCESS && g_ocl.d_sdf_img_dummy) {
            g_ocl.use_img3d = 1;
        } else {
            g_ocl.d_sdf_img_dummy = NULL;
        }
    }
    char extra_opts[128] = {0};
    if (has_fp64) {
        g_ocl.has_fp64 = 1;
        g_ocl.has_i64_atomics = has_i64a;
    } else {
        g_ocl.has_fp64 = 0;
        g_ocl.has_i64_atomics = 0;
    }
    snprintf(extra_opts, sizeof(extra_opts), "%s%s",
             has_fp64 ? " -DNEDO_HAS_FP64=1" : "",
             g_ocl.use_img3d ? " -DNEDO_USE_IMG3D=1" : "");

    g_ocl.use_ptx = 0;
    g_ocl.use_tc = 0;
    char build_opts[256];
    if (best_nv_major >= 8) {
        snprintf(build_opts, sizeof(build_opts), "-cl-mad-enable -cl-no-signed-zeros -DNEDO_NVIDIA_PTX=1 -DNEDO_USE_TC=1%s", extra_opts);
        if (nedo_ocl_build_program(best_dev, build_opts)) {
            g_ocl.use_ptx = 1;
            g_ocl.use_tc = 1;
        }
    }
    if (!g_ocl.use_tc && best_nv_major >= 7) {
        snprintf(build_opts, sizeof(build_opts), "-cl-mad-enable -cl-no-signed-zeros -DNEDO_NVIDIA_PTX=1%s", extra_opts);
        if (nedo_ocl_build_program(best_dev, build_opts)) {
            g_ocl.use_ptx = 1;
        }
    }
    if (!g_ocl.use_ptx) {
        snprintf(build_opts, sizeof(build_opts), "-cl-mad-enable -cl-no-signed-zeros%s", extra_opts);
        if (!nedo_ocl_build_program(best_dev, build_opts)) {
            g_ocl.has_fp64 = 0;
            g_ocl.use_img3d = 0;
            if (!nedo_ocl_build_program(best_dev, "-cl-mad-enable -cl-no-signed-zeros")) {
                return 0;
            }
        }
    }

#define MAKE_K(slot, kname) do { \
    g_ocl.slot = g_ocl.clCreateKernel(g_ocl.prog, kname, &err); \
    if (err != CL_SUCCESS || !g_ocl.slot) { \
        snprintf(g_ocl.last_error, sizeof(g_ocl.last_error), "clCreateKernel(%s) failed (%d)", kname, err); \
        return 0; \
    } \
} while (0)

    MAKE_K(k_predict_substep,     "k_predict_substep");
    MAKE_K(k_frame_checkpoint,    "k_frame_checkpoint");
    MAKE_K(k_project_substep,     "k_project_substep");
    MAKE_K(k_commit_substep,      "k_commit_substep");
    MAKE_K(k_vertex_grad,         "k_vertex_grad");
    MAKE_K(k_cloth_elastic_grad,  "k_cloth_elastic_grad");
    MAKE_K(k_tet_grad,            "k_tet_grad");
    MAKE_K(k_body_bvh_query,      "k_body_bvh_query");
    MAKE_K(k_bake_static_sdf,     "k_bake_static_sdf");
    MAKE_K(k_bvh_refit,           "k_bvh_refit");
    MAKE_K(k_skin_points,         "k_skin_points");
    MAKE_K(k_skin_delta,          "k_skin_delta");
    MAKE_K(k_skin_apply,          "k_skin_apply");
    MAKE_K(k_skin_shell_offset,   "k_skin_shell_offset");
    MAKE_K(k_skin_shell_bias,     "k_skin_shell_bias");
    MAKE_K(k_body_aabb_build_mark,"k_body_aabb_build_mark");
    MAKE_K(k_body_pair_bp,        "k_body_pair_bp");
    MAKE_K(k_body_pair_np,        "k_body_pair_np");
    MAKE_K(k_sc_prep_clear,       "k_sc_prep_clear");
    MAKE_K(k_sc_insert_all,       "k_sc_insert_all");
    MAKE_K(k_sc_detect_all,       "k_sc_detect_all");
    MAKE_K(k_sc_contact_grad_all, "k_sc_contact_grad_all");
    MAKE_K(k_dat_pred_prep,       "k_dat_pred_prep");
    MAKE_K(k_dat_init,            "k_dat_init");
    MAKE_K(k_propose_dat_init,    "k_propose_dat_init");
    MAKE_K(k_dat_prim_bounds,     "k_dat_prim_bounds");
    MAKE_K(k_dat_recover,        "k_dat_recover");
    MAKE_K(k_dat_clip_all,        "k_dat_clip_all");
    MAKE_K(k_dat_apply_pred,      "k_dat_apply_pred");
    MAKE_K(k_dat_apply_accept,    "k_dat_apply_accept");
    MAKE_K(k_grad_stats,         "k_grad_stats");
    MAKE_K(k_pool_scale_final,   "k_pool_scale_final");
    MAKE_K(k_update_only,        "k_update_only");
    MAKE_K(k_propose_step,       "k_propose_step");
    MAKE_K(k_accept_history,     "k_accept_history");
    MAKE_K(k_update_step,        "k_update_step");
    MAKE_K(k_rigid_output,       "k_rigid_output");
    MAKE_K(k_rigid_pool_dir_f32, "k_rigid_pool_dir_f32");
    MAKE_K(k_tet_diag_descent,          "k_tet_diag_descent");
    MAKE_K(k_rb_predict_collide_ground, "k_rb_predict_collide_ground");
    MAKE_K(k_rb_collide_pairs,          "k_rb_collide_pairs");
    MAKE_K(k_rb_forces_features,        "k_rb_forces_features");
    MAKE_K(k_rb_scale_update,           "k_rb_scale_update");
    MAKE_K(k_rb_finish,                 "k_rb_finish");
    MAKE_K(k_rb_pgs_step,               "k_rb_pgs_step");

    if (g_ocl.use_tc) {
        MAKE_K(k_feat_norm,        "k_feat_norm_f16");
        MAKE_K(k_gemm,             "k_tc_gemm_f16");
        MAKE_K(k_rigid_gemm16,     "k_rigid_gemm16");
        MAKE_K(k_rigid_gemm16_cond,"k_rigid_gemm16_cond");
        MAKE_K(k_gemm_n3,          "k_gemm_n3_f16");
        MAKE_K(k_layer_norm,       "k_layer_norm_f16");
        MAKE_K(k_csr_mean,         "k_csr_mean_f16");
        MAKE_K(k_pool_part,        "k_pool_part_f16");
        MAKE_K(k_fused_encode_w96, "k_fused_encode_w96");
        MAKE_K(k_fused_update_w96, "k_fused_update_w96");
        MAKE_K(k_rigid_fused_encode_w192, "k_rigid_fused_encode_w192");
        MAKE_K(k_rigid_fused_msg_w192,    "k_rigid_fused_msg_w192");
        MAKE_K(k_rigid_fused_head_w192,   "k_rigid_fused_head_w192");
        MAKE_K(k_rigid_fused_update_w192, "k_rigid_fused_update_w192");
        snprintf(g_ocl.info_str, sizeof(g_ocl.info_str), "GPU OpenCL + Fused TensorCore FP16 (%s)", g_ocl.device_name);
    } else {
        MAKE_K(k_feat_norm,  "k_feat_norm");
        MAKE_K(k_gemm,       "k_gemm_32x32");
        MAKE_K(k_gemm_n3,    "k_gemm_n3");
        MAKE_K(k_layer_norm, "k_layer_norm");
        MAKE_K(k_csr_mean,   "k_csr_mean");
        MAKE_K(k_pool_part,  "k_pool_part");
        snprintf(g_ocl.info_str, sizeof(g_ocl.info_str), "GPU OpenCL FP32 (%s)", g_ocl.device_name);
    }
#undef MAKE_K

    g_ocl.available = 1;
    return 1;
}

/* =========================================================================
 * VRAM Buffers & Caches
 * ========================================================================= */
static int ocl_ensure_buf(cl_mem *mem, size_t *cap, size_t bytes, cl_mem_flags flags) {
    if (bytes < 64) bytes = 64;
    if (*mem && *cap >= bytes) return 1;
    if (*mem) { g_ocl.clReleaseMemObject(*mem); *mem = NULL; *cap = 0; }
    size_t alloc_sz = bytes + (bytes >> 2) + 256;
    cl_int err = CL_SUCCESS;
    *mem = g_ocl.clCreateBuffer(g_ocl.ctx, flags, alloc_sz, NULL, &err);
    if (err != CL_SUCCESS || !*mem) { *mem = NULL; return 0; }
    *cap = alloc_sz;
    return 1;
}

/* For CL_FALSE the source must live through a later in-order fence. Use
 * CL_TRUE for scratch storage or at the end of a caller-owned upload batch. */
static int ocl_upload_ro(cl_mem *mem, size_t *cap, const void *src, size_t bytes, cl_bool blocking) {
    if (!ocl_ensure_buf(mem, cap, bytes, CL_MEM_READ_ONLY)) return 0;
    if (bytes == 0 || !src) return 1;
    return g_ocl.clEnqueueWriteBuffer(g_ocl.queue, *mem, blocking, 0, bytes, src, 0, NULL, NULL) == CL_SUCCESS;
}

static int ocl_upload_static(cl_mem *mem, size_t *cap, const void *src, size_t bytes) {
    return ocl_upload_ro(mem, cap, src, bytes, CL_FALSE);
}

/* Mesh contact exclusions come from NeDO as sorted row*stride+column keys.
 * Convert once to CSR with absolute offsets. An empty row is then one lookup,
 * and every partner test stays within one primitive's contiguous neighbor list.
 * The row and column dimensions and the original membership are unchanged. */
static int zhilan_upload_filter(cl_mem *mem, size_t *cap, const int64_t *keys,
                                 int len, int rows, int stride) {
    if (!keys || len<=0 || rows<=0 || stride<=0 || (int64_t)rows+1+len > INT32_MAX) return 0;
    size_t sz = ((size_t)rows+1+len) * sizeof(int32_t);
    int32_t *csr = (int32_t *)malloc(sz);
    if (!csr) return 0;
    int out=rows+1, i=0;
    for (int r=0; r<rows; ++r) {
        csr[r]=out;
        int64_t base = (int64_t)r * stride;
        while (i<len && keys[i] < base+stride) {
            if (keys[i] < base || (i && keys[i] < keys[i-1])) {free(csr); return 0;}
            csr[out++] = (int32_t)(keys[i++]-base);
        }
    }
    csr[rows]=out;
    int ok = i==len && ocl_upload_ro(mem,cap,csr,sz,CL_TRUE);
    free(csr);
    return ok;
}

static int ocl_upload_rw_async(cl_mem *mem, size_t *cap, const void *src, size_t bytes) {
    if (!ocl_ensure_buf(mem, cap, bytes, CL_MEM_READ_WRITE)) return 0;
    if (bytes == 0 || !src) return 1;
    return g_ocl.clEnqueueWriteBuffer(g_ocl.queue, *mem, CL_FALSE, 0, bytes, src, 0, NULL, NULL) == CL_SUCCESS;
}

/* Setup failed before the usual frame-end read. Some queued commands may
 * still refer to caller-owned arrays. Only drain on the error path. */
static int ocl_fail_pending(void) {
    g_ocl.clFinish(g_ocl.queue);
    return -1;
}

/* Convert (K, N) row-major FP32 weights -> (N, K_pad) row-major FP16 for Tensor Core mma.sync */
static int ocl_upload_weight_f16_T(cl_mem *mem, size_t *cap, const float *src, int K, int N, int K_pad) {
    size_t total = (size_t)K_pad * (size_t)N;
    uint16_t *tmp = (uint16_t *)calloc(total, sizeof(uint16_t));
    if (!tmp) return 0;
    for (int n = 0; n < N; ++n) {
        uint16_t *dst_row = tmp + (size_t)n * K_pad;
        for (int k = 0; k < K; ++k) {
            dst_row[k] = nedo_f32_to_f16_cpu(src[(size_t)k * N + n]);
        }
    }
    int ok = ocl_upload_ro(mem, cap, tmp, total * sizeof(uint16_t), CL_TRUE);
    free(tmp);
    return ok;
}

typedef struct {
    uint64_t weights_id;
    int W;
    cl_mem b[24];
    size_t cap[24];
    cl_mem d_enc_w0_p16;
    size_t cap_enc_w0_p16;
} NedoOclWeightsCache;

static NedoOclWeightsCache g_ocl_weights = {0};

static int ocl_sync_weights(uint64_t weights_id, int W, const float *const w_ptrs[24]) {
    if (g_ocl_weights.weights_id == weights_id && g_ocl_weights.W == W && g_ocl_weights.b[0] != NULL) return 1;
    g_ocl_weights.W = 0; /* A partial upload must not hit the previous key. */
    size_t w = (size_t)W;
    int tc_k[24] = { 9, 0, W, 0, 0, 0, W, 0, 0, 0, W, 0, 4*W, 0, 0, 0, W, 0, 0, 0, 0, 0, 0, 0 };
    int tc_n[24] = { W, 0, W, 0, 0, 0, W, 0, 0, 0, 4*W, 0, W, 0, 0, 0, W, 0, 0, 0, 0, 0, 0, 0 };
    size_t sizes[24] = {
        9*w, w, w*w, w, w, w, w*w, w, w, w, w*4*w, 4*w,
        4*w*w, w, w, w, w*w, w, w*3, 3, w*w, w, w*3, 3
    };
    for (int i = 0; i < 24; ++i) {
        if (g_ocl.use_tc && tc_k[i] > 0) {
            if (!ocl_upload_weight_f16_T(&g_ocl_weights.b[i], &g_ocl_weights.cap[i], w_ptrs[i], tc_k[i], tc_n[i], tc_k[i])) return 0;
        } else {
            if (!ocl_upload_static(&g_ocl_weights.b[i], &g_ocl_weights.cap[i], w_ptrs[i], sizes[i] * sizeof(float))) return 0;
        }
    }
    if (g_ocl.use_tc && W == 96) {
        if (!ocl_upload_weight_f16_T(&g_ocl_weights.d_enc_w0_p16, &g_ocl_weights.cap_enc_w0_p16, w_ptrs[0], 9, 96, 16)) return 0;
    }
    g_ocl_weights.weights_id = weights_id;
    g_ocl_weights.W = W;
    return 1;
}

typedef struct {
    int active;
    uint64_t sig;
    int is_static;
    int num_verts;
    int num_tris;
    int num_nodes;
    cl_mem d_prev_verts; size_t cap_prev_verts;
    cl_mem d_curr_verts; size_t cap_curr_verts;
    cl_mem d_tris;       size_t cap_tris;
    cl_mem d_node_lo;    size_t cap_node_lo;
    cl_mem d_node_hi;    size_t cap_node_hi;
    cl_mem d_node_lr;    size_t cap_node_lr;
    cl_mem d_node_skip;  size_t cap_node_skip;
    cl_mem d_tri_order;  size_t cap_tri_order;
    cl_mem d_parent;     size_t cap_parent;
    cl_mem d_leaf_nodes; size_t cap_leaf_nodes;
    cl_mem d_visit;      size_t cap_visit;
    /* GPU Narrow-Band 3D SDF acceleration (static colliders only) */
    cl_mem d_sdf_buf;    size_t cap_sdf_buf;
    cl_mem d_sdf_img;
    int sdf_img_w, sdf_img_h, sdf_img_d;
    int sdf_active, sdf_nx, sdf_ny, sdf_nz;
    float sdf_lo[3], sdf_h, sdf_pad;
    int num_leaves;
    int gpu_refit_pass;
    NedoFlatBVH host_bvh;
    float   *host_prev_verts; size_t cap_host_prev_verts;
    float   *host_curr_verts; size_t cap_host_curr_verts;
    int32_t *host_tris;       size_t cap_host_tris;
    int32_t *host_parent;     size_t cap_host_parent;
    int32_t *host_leaves;     size_t cap_host_leaves;
    int bvh_in_flight;
    int refit_count;
    int has_valid_curr_vram;
    uint64_t stat_rebuild;
    uint64_t stat_refit;
    uint64_t stat_static_hit;
} NedoOclColliderBVH;

static NedoOclColliderBVH g_ocl_col = {0};
static NedoOclColliderBVH g_ocl_col_static = {0};

#ifndef CL_DEVICE_GLOBAL_MEM_SIZE
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#endif
#define NEDO_OCL_MESH_SLOTS      8
#define NEDO_OCL_MESH_SLOTS_MAX  4096
#define NEDO_OCL_MESH_BUDGET_MIN (64ULL * 1024ULL * 1024ULL)
#define NEDO_OCL_MESH_BUDGET_DEF (256ULL * 1024ULL * 1024ULL)
#define NEDO_OCL_MESH_BUDGET_MAX (2048ULL * 1024ULL * 1024ULL)
typedef struct {
    uint64_t mesh_id;
    uint64_t geom_version;
    uint64_t state_version;
    uint64_t last_used;
    int N, num_cloth_verts, num_cloth_faces;
    int num_faces, num_edges, num_hinges, num_tets, num_neighbors, num_stitches;
    int num_vt_filter, num_ee_filter;
    int has_face_mat, has_tet_lame;
    int ls_which; /* 0 -> d_ls_a, 1 -> d_ls_b */
    int state_vram_only; /* 1 if live vel/history exists only in VRAM (never evict) */
    int is_transient;    /* 1 for overflow scratch slot (forces full readback from frame 1) */

    /* Static topology & rest geometry */
    cl_mem d_pinned;     size_t cap_pinned;
    cl_mem d_surf_mask;  size_t cap_surf_mask;
    cl_mem d_neighbors;  size_t cap_neighbors;
    cl_mem d_row_ptr;    size_t cap_row_ptr;
    cl_mem d_mass;       size_t cap_mass;
    cl_mem d_faces;      size_t cap_faces;
    cl_mem d_edges;      size_t cap_edges;
    cl_mem d_vt_filter;  size_t cap_vt_filter;
    cl_mem d_ee_filter;  size_t cap_ee_filter;
    cl_mem d_dm_inv;     size_t cap_dm_inv;
    cl_mem d_area;       size_t cap_area;
    cl_mem d_cloth_mat;  size_t cap_cloth_mat;
    cl_mem d_hinges;     size_t cap_hinges;
    cl_mem d_bend_w;     size_t cap_bend_w;
    /* A disjoint point seam is projected in parallel. Multiway / sliding
     * stitches stay with NeDO's energy, never concurrently writing a point. */
    cl_mem d_seam_mate; size_t cap_seam_mate;
    cl_mem d_st_idx;     size_t cap_st_idx;
    cl_mem d_st_rat;     size_t cap_st_rat;
    cl_mem d_tets;       size_t cap_tets;
    cl_mem d_tet_dm;     size_t cap_tet_dm;
    cl_mem d_tet_vol;    size_t cap_tet_vol;
    cl_mem d_tet_lame;   size_t cap_tet_lame;

    /* Persistent VRAM simulation state across frames! */
    cl_mem d_pos;        size_t cap_pos;
    cl_mem d_vel;        size_t cap_vel;
    cl_mem d_prev_vel;   size_t cap_prev_vel;
    cl_mem d_last_grad;  size_t cap_last_grad;
    cl_mem d_last_upd;   size_t cap_last_upd;
    cl_mem d_ls_a;       size_t cap_ls_a;
    cl_mem d_ls_b;       size_t cap_ls_b;
} NedoOclMeshSlot;

static NedoOclMeshSlot *g_ocl_meshes = NULL;
static int g_ocl_mesh_cap = 0;
static NedoOclMeshSlot g_ocl_scratch_mesh = {0};
static size_t g_ocl_mesh_budget_cached = 0;
static uint64_t g_ocl_use_tick = 0;

static void ocl_invalidate_mesh_aux(uint64_t mesh_id);

static void ocl_release_cl_buf(cl_mem *mem, size_t *cap) {
    if (*mem) {
        if (g_ocl.clReleaseMemObject) g_ocl.clReleaseMemObject(*mem);
        *mem = NULL;
    }
    *cap = 0;
}

static void ocl_release_mesh_slot_buffers(NedoOclMeshSlot *ms) {
    if (!ms) return;
    ocl_release_cl_buf(&ms->d_pinned,    &ms->cap_pinned);
    ocl_release_cl_buf(&ms->d_surf_mask, &ms->cap_surf_mask);
    ocl_release_cl_buf(&ms->d_neighbors, &ms->cap_neighbors);
    ocl_release_cl_buf(&ms->d_row_ptr,   &ms->cap_row_ptr);
    ocl_release_cl_buf(&ms->d_mass,      &ms->cap_mass);
    ocl_release_cl_buf(&ms->d_faces,     &ms->cap_faces);
    ocl_release_cl_buf(&ms->d_edges,     &ms->cap_edges);
    ocl_release_cl_buf(&ms->d_vt_filter, &ms->cap_vt_filter);
    ocl_release_cl_buf(&ms->d_ee_filter, &ms->cap_ee_filter);
    ocl_release_cl_buf(&ms->d_dm_inv,    &ms->cap_dm_inv);
    ocl_release_cl_buf(&ms->d_area,      &ms->cap_area);
    ocl_release_cl_buf(&ms->d_cloth_mat, &ms->cap_cloth_mat);
    ocl_release_cl_buf(&ms->d_hinges,    &ms->cap_hinges);
    ocl_release_cl_buf(&ms->d_bend_w,    &ms->cap_bend_w);
    ocl_release_cl_buf(&ms->d_seam_mate, &ms->cap_seam_mate);
    ocl_release_cl_buf(&ms->d_st_idx,    &ms->cap_st_idx);
    ocl_release_cl_buf(&ms->d_st_rat,    &ms->cap_st_rat);
    ocl_release_cl_buf(&ms->d_tets,      &ms->cap_tets);
    ocl_release_cl_buf(&ms->d_tet_dm,    &ms->cap_tet_dm);
    ocl_release_cl_buf(&ms->d_tet_vol,   &ms->cap_tet_vol);
    ocl_release_cl_buf(&ms->d_tet_lame,  &ms->cap_tet_lame);
    ocl_release_cl_buf(&ms->d_pos,       &ms->cap_pos);
    ocl_release_cl_buf(&ms->d_vel,       &ms->cap_vel);
    ocl_release_cl_buf(&ms->d_prev_vel,  &ms->cap_prev_vel);
    ocl_release_cl_buf(&ms->d_last_grad, &ms->cap_last_grad);
    ocl_release_cl_buf(&ms->d_last_upd,  &ms->cap_last_upd);
    ocl_release_cl_buf(&ms->d_ls_a,      &ms->cap_ls_a);
    ocl_release_cl_buf(&ms->d_ls_b,      &ms->cap_ls_b);
}

static size_t ocl_mesh_slot_bytes(const NedoOclMeshSlot *ms) {
    if (!ms) return 0;
    return ms->cap_pinned + ms->cap_surf_mask + ms->cap_neighbors + ms->cap_row_ptr +
           ms->cap_mass + ms->cap_faces + ms->cap_edges + ms->cap_vt_filter +
           ms->cap_ee_filter + ms->cap_dm_inv + ms->cap_area + ms->cap_cloth_mat +
           ms->cap_hinges + ms->cap_bend_w + ms->cap_seam_mate + ms->cap_st_idx + ms->cap_st_rat +
           ms->cap_tets + ms->cap_tet_dm + ms->cap_tet_vol + ms->cap_tet_lame +
           ms->cap_pos + ms->cap_vel + ms->cap_prev_vel + ms->cap_last_grad +
           ms->cap_last_upd + ms->cap_ls_a + ms->cap_ls_b;
}

static void ocl_reset_mesh_slot_meta(NedoOclMeshSlot *ms) {
    /* Only the prefix is metadata; retain allocated device buffers for reuse. */
    memset(ms, 0, offsetof(NedoOclMeshSlot, d_pinned));
}

static size_t ocl_est_buf_bytes(size_t bytes) {
    if (bytes < 64) bytes = 64;
    return bytes + (bytes >> 2) + 256;
}

static size_t ocl_estimate_mesh_bytes(
    int N, int num_cloth_faces, int num_neighbors,
    int num_faces, int num_edges, int num_hinges, int num_stitches, int num_tets,
    int num_vt_filter, int num_ee_filter, int has_fm, int has_tl, int include_state
) {
    size_t n = (N > 0) ? (size_t)N : 1;
    size_t total = 0;
    total += ocl_est_buf_bytes(n * sizeof(uint8_t));
    total += ocl_est_buf_bytes((size_t)(num_neighbors > 0 ? num_neighbors : 1) * sizeof(int32_t));
    total += ocl_est_buf_bytes((n + 1) * sizeof(int32_t));
    if (include_state) {
        total += ocl_est_buf_bytes(n * sizeof(float));
        total += ocl_est_buf_bytes(n * sizeof(uint8_t));
        if (num_faces > 0)     total += ocl_est_buf_bytes((size_t)num_faces * 3 * sizeof(int32_t));
        if (num_edges > 0)     total += ocl_est_buf_bytes((size_t)num_edges * 2 * sizeof(int32_t));
        if (num_vt_filter > 0) total += ocl_est_buf_bytes(((size_t)N+1+num_vt_filter)*sizeof(int32_t));
        if (num_ee_filter > 0) total += ocl_est_buf_bytes(((size_t)num_edges+1+num_ee_filter)*sizeof(int32_t));
        if (num_cloth_faces > 0) {
            total += ocl_est_buf_bytes((size_t)num_cloth_faces * 4 * sizeof(float));
            total += ocl_est_buf_bytes((size_t)num_cloth_faces * sizeof(float));
            if (has_fm) total += ocl_est_buf_bytes((size_t)num_cloth_faces * 3 * sizeof(float));
        }
        if (num_hinges > 0) {
            total += ocl_est_buf_bytes((size_t)num_hinges * 4 * sizeof(int32_t));
            total += ocl_est_buf_bytes((size_t)num_hinges * sizeof(float));
        }
        if (num_stitches > 0) {
            total += ocl_est_buf_bytes((size_t)N * sizeof(int32_t));
        total += ocl_est_buf_bytes((size_t)num_stitches * 3 * sizeof(int32_t));
            total += ocl_est_buf_bytes((size_t)num_stitches * sizeof(float));
        }
        if (num_tets > 0) {
            total += ocl_est_buf_bytes((size_t)num_tets * 4 * sizeof(int32_t));
            total += ocl_est_buf_bytes((size_t)num_tets * 9 * sizeof(float));
            total += ocl_est_buf_bytes((size_t)num_tets * sizeof(float));
            if (has_tl) total += ocl_est_buf_bytes((size_t)num_tets * 2 * sizeof(float));
        }
        total += 5 * ocl_est_buf_bytes(n * 3 * sizeof(float));
        total += 2 * ocl_est_buf_bytes(64);
    }
    return total;
}

static size_t ocl_mesh_vram_budget(void) {
    const char *env_bytes = getenv("NEDO_OCL_MESH_BUDGET_BYTES");
    if (env_bytes && env_bytes[0] != '\0') {
        char *endp = NULL;
        unsigned long long v = strtoull(env_bytes, &endp, 10);
        if (endp != env_bytes) return (size_t)v;
    }
    const char *env_mb = getenv("NEDO_OCL_MESH_BUDGET_MB");
    if (env_mb && env_mb[0] != '\0') {
        char *endp = NULL;
        unsigned long long v = strtoull(env_mb, &endp, 10);
        if (endp != env_mb) {
            if (v > (unsigned long long)(SIZE_MAX / (1024ULL * 1024ULL))) return SIZE_MAX;
            return (size_t)(v * 1024ULL * 1024ULL);
        }
    }
    if (g_ocl_mesh_budget_cached != 0) return g_ocl_mesh_budget_cached;
    size_t budget = NEDO_OCL_MESH_BUDGET_DEF;
    if (g_ocl.clGetDeviceInfo && g_ocl.device) {
        cl_ulong global_mem = 0;
        if (g_ocl.clGetDeviceInfo(g_ocl.device, CL_DEVICE_GLOBAL_MEM_SIZE,
                                  sizeof(global_mem), &global_mem, NULL) == CL_SUCCESS &&
            global_mem > 0) {
            cl_ulong quarter = global_mem / 4ULL;
            if (quarter < NEDO_OCL_MESH_BUDGET_MIN) quarter = NEDO_OCL_MESH_BUDGET_MIN;
            if (quarter > NEDO_OCL_MESH_BUDGET_MAX) quarter = NEDO_OCL_MESH_BUDGET_MAX;
            budget = (size_t)quarter;
        }
    }
    g_ocl_mesh_budget_cached = budget;
    return budget;
}

static NedoOclMeshSlot *ocl_prepare_scratch_slot(uint64_t mesh_id) {
    if (mesh_id == 0 || g_ocl_scratch_mesh.mesh_id != mesh_id) {
        uint64_t old_id = g_ocl_scratch_mesh.mesh_id;
        ocl_invalidate_mesh_aux(old_id);
        ocl_reset_mesh_slot_meta(&g_ocl_scratch_mesh);
    }
    g_ocl_scratch_mesh.is_transient = 1;
    g_ocl_scratch_mesh.last_used = ++g_ocl_use_tick;
    return &g_ocl_scratch_mesh;
}

static NedoOclMeshSlot *ocl_get_mesh_slot_ex(uint64_t mesh_id, size_t est_bytes) {
    if (mesh_id == 0) return ocl_prepare_scratch_slot(0);

    if (!g_ocl_meshes) {
        g_ocl_meshes = (NedoOclMeshSlot *)calloc(NEDO_OCL_MESH_SLOTS, sizeof(NedoOclMeshSlot));
        if (!g_ocl_meshes) return ocl_prepare_scratch_slot(mesh_id);
        g_ocl_mesh_cap = NEDO_OCL_MESH_SLOTS;
    }

    /* Hits need only the key, not a capacity sum over every preceding slot. */
    for (int i = 0; i < g_ocl_mesh_cap; ++i) {
        if (g_ocl_meshes[i].mesh_id == mesh_id) {
            g_ocl_meshes[i].is_transient = 0;
            g_ocl_meshes[i].last_used = ++g_ocl_use_tick;
            return &g_ocl_meshes[i];
        }
    }

    size_t budget = ocl_mesh_vram_budget();
    if (est_bytes > budget) return ocl_prepare_scratch_slot(mesh_id);
    int free_idx = -1, evict_idx = -1;
    uint64_t evict_tick = UINT64_MAX;
    size_t total_resident_bytes = 0;
    for (int i = 0; i < g_ocl_mesh_cap; ++i) {
        total_resident_bytes += ocl_mesh_slot_bytes(&g_ocl_meshes[i]);
        if (g_ocl_meshes[i].mesh_id == 0) {
            if (free_idx < 0) free_idx = i;
        } else if (!g_ocl_meshes[i].state_vram_only && g_ocl_meshes[i].last_used < evict_tick) {
            evict_tick = g_ocl_meshes[i].last_used;
            evict_idx = i;
        }
    }

    /* Enforce soft VRAM budget: reclaim only safely-evictable slots (never state_vram_only). */
    while (total_resident_bytes > budget - est_bytes) {
        int victim = -1;
        uint64_t victim_tick = UINT64_MAX;
        for (int i = 0; i < g_ocl_mesh_cap; ++i) {
            if (g_ocl_meshes[i].state_vram_only) continue;
            size_t sb = ocl_mesh_slot_bytes(&g_ocl_meshes[i]);
            if (sb == 0) continue;
            if (g_ocl_meshes[i].mesh_id == 0) {
                victim = i;
                break;
            }
            if (g_ocl_meshes[i].last_used < victim_tick) {
                victim_tick = g_ocl_meshes[i].last_used;
                victim = i;
            }
        }
        if (victim < 0) break;
        size_t freed = ocl_mesh_slot_bytes(&g_ocl_meshes[victim]);
        uint64_t old_id = g_ocl_meshes[victim].mesh_id;
        ocl_release_mesh_slot_buffers(&g_ocl_meshes[victim]);
        ocl_reset_mesh_slot_meta(&g_ocl_meshes[victim]);
        ocl_invalidate_mesh_aux(old_id);
        total_resident_bytes = (freed <= total_resident_bytes) ? (total_resident_bytes - freed) : 0;
        if (free_idx < 0) free_idx = victim;
    }

    /* Budget exhausted by live VRAM-only meshes (or single mesh exceeds budget): use overflow scratch slot. */
    if (total_resident_bytes > budget - est_bytes) {
        return ocl_prepare_scratch_slot(mesh_id);
    }

    /* Any reclamation sets free_idx, so evict_idx is used only if still valid. */
    int idx = -1;
    if (free_idx >= 0) {
        idx = free_idx;
    } else if (g_ocl_mesh_cap < NEDO_OCL_MESH_SLOTS_MAX) {
        int new_cap = g_ocl_mesh_cap * 2;
        if (new_cap > NEDO_OCL_MESH_SLOTS_MAX) new_cap = NEDO_OCL_MESH_SLOTS_MAX;
        NedoOclMeshSlot *grown = (NedoOclMeshSlot *)realloc(
            g_ocl_meshes, (size_t)new_cap * sizeof(NedoOclMeshSlot)
        );
        if (grown) {
            memset(grown + g_ocl_mesh_cap, 0, (size_t)(new_cap - g_ocl_mesh_cap) * sizeof(NedoOclMeshSlot));
            idx = g_ocl_mesh_cap;
            g_ocl_meshes = grown;
            g_ocl_mesh_cap = new_cap;
        } else if (evict_idx >= 0) {
            idx = evict_idx;
        } else {
            return ocl_prepare_scratch_slot(mesh_id);
        }
    } else if (evict_idx >= 0) {
        idx = evict_idx;
    } else {
        return ocl_prepare_scratch_slot(mesh_id);
    }

    if (g_ocl_scratch_mesh.mesh_id == mesh_id) {
        ocl_reset_mesh_slot_meta(&g_ocl_scratch_mesh);
        g_ocl_scratch_mesh.is_transient = 1;
    }

    NedoOclMeshSlot *ms = &g_ocl_meshes[idx];
    if (ms->mesh_id != 0) {
        ocl_invalidate_mesh_aux(ms->mesh_id);
    }
    if (est_bytes > 0 && ocl_mesh_slot_bytes(ms) > est_bytes * 2 + 65536) {
        ocl_release_mesh_slot_buffers(ms);
    }
    ocl_reset_mesh_slot_meta(ms);
    ms->is_transient = 0;
    ms->last_used = ++g_ocl_use_tick;
    return ms;
}

typedef struct {
    cl_mem d_candidate;   size_t cap_candidate;
    cl_mem d_proposed;    size_t cap_proposed;
    cl_mem d_target;      size_t cap_target;
    cl_mem d_inertial;    size_t cap_inertial;
    cl_mem d_current;     size_t cap_current;
    cl_mem d_grad;        size_t cap_grad;
    cl_mem d_raw_grad;    size_t cap_raw_grad;
    cl_mem d_last_grad;   size_t cap_last_grad;
    cl_mem d_last_update; size_t cap_last_update;
    cl_mem d_update_out;  size_t cap_update_out;
    cl_mem d_log_scale_a; size_t cap_log_scale_a;
    cl_mem d_log_scale_b; size_t cap_log_scale_b;
    cl_mem d_scale_exp;   size_t cap_scale_exp;
    cl_mem d_scalars;     size_t cap_scalars;
    cl_mem d_feat;        size_t cap_feat;
    cl_mem d_h;           size_t cap_h;
    cl_mem d_tmp1;        size_t cap_tmp1;
    cl_mem d_tmp2;        size_t cap_tmp2;
    cl_mem d_mlp_mid;     size_t cap_mlp_mid;
    cl_mem d_dir_out;     size_t cap_dir_out;
    cl_mem d_pool_part;   size_t cap_pool_part;
    cl_mem d_body_pts;    size_t cap_body_pts;
    cl_mem d_body_disp;   size_t cap_body_disp;
    cl_mem d_body_nrm;    size_t cap_body_nrm;
    cl_mem d_pin_prev;    size_t cap_pin_prev;
    cl_mem d_pin_curr;    size_t cap_pin_curr;

    /* Zero-sync self-collision + Motion-AABB DAT workspace */
    uint64_t sc_owner_mesh;
    uint64_t sc_owner_state;
    float    sc_owner_radius;
    cl_mem d_sc_ref;      size_t cap_sc_ref;
    cl_mem d_dat_disp;    size_t cap_dat_disp;
    cl_mem d_dat_frac;    size_t cap_dat_frac;
    cl_mem d_flag_a;      size_t cap_flag_a;
    cl_mem d_flag_b;      size_t cap_flag_b;
    cl_mem d_sc_overflow; size_t cap_sc_overflow;
    cl_mem d_checkpoint;  size_t cap_checkpoint;
    cl_mem d_v_boxes;     size_t cap_v_boxes;
    cl_mem d_f_boxes;     size_t cap_f_boxes;
    cl_mem d_e_boxes;     size_t cap_e_boxes;
    cl_mem d_v_head;      size_t cap_v_head;
    cl_mem d_v_next;      size_t cap_v_next;
    cl_mem d_v_cell;      size_t cap_v_cell;
    cl_mem d_e_head;      size_t cap_e_head;
    cl_mem d_e_next;      size_t cap_e_next;
    cl_mem d_e_cell;      size_t cap_e_cell;
    cl_mem d_vt_v;        size_t cap_vt_v;
    cl_mem d_vt_f;        size_t cap_vt_f;
    cl_mem d_ee_a;        size_t cap_ee_a;
    cl_mem d_ee_b;        size_t cap_ee_b;
    cl_mem d_sc_counts;   size_t cap_sc_counts;
    int max_sc_pairs;
    /* Interactive mouse grab spring targets: float4(tx, ty, tz, k_spring) per vertex */
    cl_mem d_grab_tgt_k;  size_t cap_grab_tgt_k;
    cl_mem d_cuff_mu; size_t cap_cuff_mu;
    cl_mem d_bend_memory, d_bend_backup;
    size_t cap_bend_memory, cap_bend_backup;
    uint64_t bend_mesh_id; int bend_count; float bend_ratio;
    cl_mem d_limit; size_t cap_limit;
    uint64_t limit_mesh_id; int limit_n, limit_num;
    uint64_t cuff_mesh_id; int cuff_n; float cuff_dynamic;
    uint64_t grab_mesh_id;
    int grab_active;
    /* Tiny-patch GPU FEM diagonal descent (<= 8 free nodes, avoids learned-optimizer drift) */
    cl_mem d_tiny_diag;   size_t cap_tiny_diag;
    uint64_t tiny_diag_mesh_id;
    int tiny_diag_active;
    /* Per-vertex body tag (>0 skips intra-body contacts in unified deformable worlds) */
    cl_mem d_no_self_body; size_t cap_no_self_body;
    int32_t *host_no_self_body; int cap_host_no_self;
    uint64_t no_self_mesh_id;
    uint64_t no_self_geom_version;
    int no_self_n;
    int no_self_active;
    int no_self_num_bodies;
    int no_self_has_zero;
    /* Body-level pairwise intersection-box broadphase buffers (up to 256 bodies x 16 boxes) */
    cl_mem d_sc_body_icount;   size_t cap_sc_body_icount;
    cl_mem d_sc_body_ibox;     size_t cap_sc_body_ibox;
    cl_mem d_sc_body_any;      size_t cap_sc_body_any;
    cl_mem d_pred_body_active; size_t cap_pred_body_active;
    cl_mem d_pred_body_any;    size_t cap_pred_body_any;
    /* Pairwise shared-memory narrowphase buffers (pure contiguous multi-body soft bodies) */
    cl_mem d_body_ranges;      size_t cap_body_ranges;
    cl_mem d_pair_ab;          size_t cap_pair_ab;
    cl_mem d_pair_ibox;        size_t cap_pair_ibox;
    cl_mem d_pair_count;       size_t cap_pair_count;
    /* Per-vertex OGC local safe-radius field (certified against all other body AABBs) */
    cl_mem d_ogc_r;            size_t cap_ogc_r;
    int ogc_valid;
    uint64_t pair_bp_mesh_id;
    uint64_t pair_bp_geom_version;
    int pair_bp_valid;
} NedoOclWork;

static NedoOclWork g_ocl_work = {0};

static int ocl_ensure_work(int N, int W, int num_colliders, int need_sc, int num_faces, int num_edges) {
    size_t elem_sz = g_ocl.use_tc ? sizeof(uint16_t) : sizeof(float);
    size_t s3 = (size_t)N * 3 * sizeof(float);
    size_t sf = (size_t)N * 9 * elem_sz;
    size_t sw = (size_t)N * (size_t)W * elem_sz;
    size_t s4 = (g_ocl.use_tc && W == 96) ? 64 : ((size_t)N * (size_t)(4 * W) * elem_sz);
    size_t sp = 64 * (size_t)W * sizeof(float);
    int k_col = num_colliders > 2 ? num_colliders : 2;
    size_t sb = (size_t)N * (size_t)k_col * 3 * sizeof(float);

    if (!ocl_ensure_buf(&g_ocl_work.d_candidate,   &g_ocl_work.cap_candidate,   s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_proposed,    &g_ocl_work.cap_proposed,    s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_target,      &g_ocl_work.cap_target,      s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_inertial,    &g_ocl_work.cap_inertial,    s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_current,     &g_ocl_work.cap_current,     s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_grad,        &g_ocl_work.cap_grad,        s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_raw_grad,    &g_ocl_work.cap_raw_grad,    s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_last_grad,   &g_ocl_work.cap_last_grad,   s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_last_update, &g_ocl_work.cap_last_update, s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_update_out,  &g_ocl_work.cap_update_out,  s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_log_scale_a, &g_ocl_work.cap_log_scale_a, 64, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_log_scale_b, &g_ocl_work.cap_log_scale_b, 64, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_scale_exp,   &g_ocl_work.cap_scale_exp,   64, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_scalars,     &g_ocl_work.cap_scalars,     64, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_feat,        &g_ocl_work.cap_feat,        sf, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_h,           &g_ocl_work.cap_h,           sw, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_tmp1,        &g_ocl_work.cap_tmp1,        sw, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_tmp2,        &g_ocl_work.cap_tmp2,        sw, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_mlp_mid,     &g_ocl_work.cap_mlp_mid,     s4, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_dir_out,     &g_ocl_work.cap_dir_out,     s3, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_pool_part,   &g_ocl_work.cap_pool_part,   sp, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_body_pts,    &g_ocl_work.cap_body_pts,    sb, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_body_disp,   &g_ocl_work.cap_body_disp,   sb, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_body_nrm,    &g_ocl_work.cap_body_nrm,    sb, CL_MEM_READ_WRITE)) return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_pin_prev,    &g_ocl_work.cap_pin_prev,    s3, CL_MEM_READ_ONLY))  return 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_pin_curr,    &g_ocl_work.cap_pin_curr,    s3, CL_MEM_READ_ONLY))  return 0;

    if (need_sc) {
        uint32_t v_hsz = 1024u;
        while (v_hsz < (uint32_t)(N * 2 + 16) && v_hsz < (1u << 20)) v_hsz <<= 1;
        int e_n = num_edges > 0 ? num_edges : 1;
        uint32_t e_hsz = 1024u;
        while (e_hsz < (uint32_t)(e_n * 2 + 16) && e_hsz < (1u << 20)) e_hsz <<= 1;
        int capacity = (N<16384) ? 524288 : (N<65536 ? 2097152 : 4194304);
        if (g_ocl_work.max_sc_pairs < capacity) g_ocl_work.max_sc_pairs = capacity;
        size_t pair_bytes = (size_t)g_ocl_work.max_sc_pairs * sizeof(int32_t);
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_ref,      &g_ocl_work.cap_sc_ref,      s3, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_dat_disp,    &g_ocl_work.cap_dat_disp,    s3, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_dat_frac,    &g_ocl_work.cap_dat_frac,    ((size_t)3*N + 1) * sizeof(uint32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_flag_a,      &g_ocl_work.cap_flag_a,      64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_flag_b,      &g_ocl_work.cap_flag_b,      64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_overflow, &g_ocl_work.cap_sc_overflow, 64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_v_boxes,     &g_ocl_work.cap_v_boxes,     (size_t)N * 6 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_f_boxes,     &g_ocl_work.cap_f_boxes,     (size_t)(num_faces > 0 ? num_faces : 1) * 6 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_e_boxes,     &g_ocl_work.cap_e_boxes,     (size_t)e_n * 6 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_v_head,      &g_ocl_work.cap_v_head,      (size_t)v_hsz * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_v_next,      &g_ocl_work.cap_v_next,      (size_t)N * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_v_cell,      &g_ocl_work.cap_v_cell,      (size_t)N * 4 * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_e_head,      &g_ocl_work.cap_e_head,      (size_t)e_hsz * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_e_next,      &g_ocl_work.cap_e_next,      (size_t)e_n * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_e_cell,      &g_ocl_work.cap_e_cell,      (size_t)e_n * 4 * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_vt_v,        &g_ocl_work.cap_vt_v,        pair_bytes, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_vt_f,        &g_ocl_work.cap_vt_f,        pair_bytes, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_ee_a,        &g_ocl_work.cap_ee_a,        pair_bytes, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_ee_b,        &g_ocl_work.cap_ee_b,        pair_bytes, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_counts,        &g_ocl_work.cap_sc_counts,        64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_body_icount,   &g_ocl_work.cap_sc_body_icount,   256 * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_body_ibox,     &g_ocl_work.cap_sc_body_ibox,     256 * 16 * 6 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_sc_body_any,      &g_ocl_work.cap_sc_body_any,      64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_pred_body_active, &g_ocl_work.cap_pred_body_active, 256 * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_pred_body_any,    &g_ocl_work.cap_pred_body_any,    64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_body_ranges,      &g_ocl_work.cap_body_ranges,      256 * 6 * sizeof(int32_t), CL_MEM_READ_ONLY)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_pair_ab,          &g_ocl_work.cap_pair_ab,          4096 * 2 * sizeof(int32_t), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_pair_ibox,        &g_ocl_work.cap_pair_ibox,        4096 * 6 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_pair_count,       &g_ocl_work.cap_pair_count,       64, CL_MEM_READ_WRITE)) return 0;
        if (!ocl_ensure_buf(&g_ocl_work.d_ogc_r,            &g_ocl_work.cap_ogc_r,            256 * sizeof(float), CL_MEM_READ_WRITE)) return 0;
    }
    return 1;
}

static inline size_t ocl_round_up(size_t n, size_t m) { return ((n + m - 1) / m) * m; }

/* =========================================================================
 * Kernel Dispatch Helpers
 * ========================================================================= */
static cl_int ocl_enqueue_gemm(int M, int N, int K, cl_mem A, cl_mem B, cl_mem bias, cl_mem C, int act) {
    if (N == 3 && act == 0) {
        cl_kernel k = g_ocl.k_gemm_n3;
        g_ocl.clSetKernelArg(k, 0, sizeof(int),    &M);
        g_ocl.clSetKernelArg(k, 1, sizeof(int),    &K);
        g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &A);
        g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &B);
        g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &bias);
        g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &C);
        size_t lsz = 128, gsz = ocl_round_up((size_t)M, lsz);
        return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    cl_kernel k = g_ocl.k_gemm;
    g_ocl.clSetKernelArg(k, 0, sizeof(int),    &M);
    g_ocl.clSetKernelArg(k, 1, sizeof(int),    &N);
    g_ocl.clSetKernelArg(k, 2, sizeof(int),    &K);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &A);
    g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &B);
    g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &bias);
    g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &C);
    g_ocl.clSetKernelArg(k, 7, sizeof(int),    &act);
    if (g_ocl.use_tc) {
        size_t lsz[2] = { 128, 1 };
        size_t gsz[2] = { ((size_t)(N + 31) / 32) * 128, (size_t)(M + 31) / 32 };
        return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 2, NULL, gsz, lsz, 0, NULL, NULL);
    } else {
        size_t lsz[2] = { 8, 8 };
        size_t gsz[2] = { ((size_t)(N + 31) / 32) * 8, ((size_t)(M + 31) / 32) * 8 };
        return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 2, NULL, gsz, lsz, 0, NULL, NULL);
    }
}

/* Small rigid graphs do not fill the GPU with the 32 x 32 general GEMM.
 * The separate entry point leaves cloth and tetrahedron dispatch unchanged. */
static cl_int ocl_enqueue_rigid_gemm(int M, int N, int K, cl_mem A, cl_mem B, cl_mem bias, cl_mem C, int act) {
    if (!g_ocl.use_tc || M <= 0 || M > 96 ||
        !((N == 192 && (K == 48 || K == 192 || K == 768)) || (N == 768 && K == 192))) {
        return ocl_enqueue_gemm(M, N, K, A, B, bias, C, act);
    }
    cl_kernel k = g_ocl.k_rigid_gemm16;
    cl_int err = g_ocl.clSetKernelArg(k, 0, sizeof(int), &M);
    err |= g_ocl.clSetKernelArg(k, 1, sizeof(int), &N);
    err |= g_ocl.clSetKernelArg(k, 2, sizeof(int), &K);
    err |= g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &A);
    err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &B);
    err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &bias);
    err |= g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &C);
    err |= g_ocl.clSetKernelArg(k, 7, sizeof(int), &act);
    if (err != CL_SUCCESS) return err;
    size_t local[2] = {32, 1};
    size_t global[2] = {(size_t)(N / 16) * 32, (size_t)(M + 15) / 16};
    return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 2, NULL, global, local, 0, NULL, NULL);
}

static cl_int ocl_enqueue_layernorm(int N, int W, cl_mem in_b, cl_mem gamma, cl_mem beta, cl_mem out_b) {
    cl_kernel k = g_ocl.k_layer_norm;
    g_ocl.clSetKernelArg(k, 0, sizeof(int),    &N);
    g_ocl.clSetKernelArg(k, 1, sizeof(int),    &W);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &in_b);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &gamma);
    g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &beta);
    g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &out_b);
    size_t lsz = 128, gsz = ((size_t)(N + 3) / 4) * 128;
    return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
}

static cl_int ocl_enqueue_network_d1(
    int N, int N_cloth, int W, NedoOclMeshSlot *ms,
    cl_mem d_grad_in, cl_mem d_last_grad, cl_mem d_last_update,
    cl_mem d_log_scale_in, cl_mem d_log_scale_out
) {
    cl_int err = CL_SUCCESS;
    cl_mem *wb = g_ocl_weights.b;
    /* Stage 1: two-domain grad RMS stats + zero pool_acc[2*W] */
    {
        cl_kernel k = g_ocl.k_grad_stats;
        g_ocl.clSetKernelArg(k, 0, sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1, sizeof(int),    &N_cloth);
        g_ocl.clSetKernelArg(k, 2, sizeof(int),    &W);
        g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &d_grad_in);
        g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &ms->d_pinned);
        g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &d_log_scale_in);
        g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &g_ocl_work.d_raw_grad);
        g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &g_ocl_work.d_scalars);
        g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &g_ocl_work.d_pool_part);
        size_t lsz = 256, gsz = 256;
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }

    if (g_ocl.use_tc && W == 96) {
        /* Mega-Fused W=96 Ampere Tensor Core Path (6 warps = 192 threads, zero register spills!) */
        size_t lsz = 192, gsz = ((size_t)(N + 31) / 32) * 192;
        {
            cl_kernel k = g_ocl.k_fused_encode_w96;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &N_cloth);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_raw_grad);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_last_grad);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &d_last_update);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &ms->d_pinned);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_scalars);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_weights.d_enc_w0_p16);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[1]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[2]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &wb[3]);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &wb[4]);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &wb[5]);
            g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &g_ocl_work.d_h);
            g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &g_ocl_work.d_tmp1);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        {
            cl_kernel k = g_ocl.k_fused_update_w96;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &N_cloth);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &ms->d_row_ptr);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &ms->d_neighbors);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_tmp1);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_h);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[6]);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[7]);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[8]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[9]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &wb[10]);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &wb[11]);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &wb[12]);
            g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &wb[13]);
            g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &wb[14]);
            g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &wb[15]);
            g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &wb[16]);
            g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &wb[17]);
            g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &wb[18]);
            g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &wb[19]);
            g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &g_ocl_work.d_pool_part);
            g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &g_ocl_work.d_dir_out);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        int P1 = 1;
        size_t lsz_s = 128, gsz_s = 128;
        if (N_cloth > 0) {
            int p_off = 0, ls_off = 0;
            cl_kernel k = g_ocl.k_pool_scale_final;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N_cloth);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &P1);
            g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &p_off);
            g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &ls_off);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_pool_part);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[20]);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[21]);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[22]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[23]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_log_scale_in);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_log_scale_out);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_scale_exp);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_s, &lsz_s, 0, NULL, NULL);
        }
        if (N > N_cloth) {
            int N_tet = N - N_cloth, p_off = W, ls_off = 3;
            cl_kernel k = g_ocl.k_pool_scale_final;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N_tet);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &P1);
            g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &p_off);
            g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &ls_off);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_pool_part);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[20]);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[21]);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[22]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[23]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_log_scale_in);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_log_scale_out);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_scale_exp);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_s, &lsz_s, 0, NULL, NULL);
        }
        return err;
    }

    /* General fallback path (arbitrary W <= 512 or non-Ampere FP32) */
    {
        cl_kernel k = g_ocl.k_feat_norm;
        g_ocl.clSetKernelArg(k, 0, sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1, sizeof(int),    &N_cloth);
        g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &g_ocl_work.d_raw_grad);
        g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &d_last_grad);
        g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &d_last_update);
        g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &ms->d_pinned);
        g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &g_ocl_work.d_scalars);
        g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &g_ocl_work.d_feat);
        size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    err |= ocl_enqueue_gemm(N, W, 9, g_ocl_work.d_feat, wb[0], wb[1], g_ocl_work.d_tmp1, 1);
    err |= ocl_enqueue_gemm(N, W, W, g_ocl_work.d_tmp1, wb[2], wb[3], g_ocl_work.d_h,    0);
    err |= ocl_enqueue_layernorm(N, W, g_ocl_work.d_h, wb[4], wb[5], g_ocl_work.d_tmp1);
    {
        cl_kernel k = g_ocl.k_csr_mean;
        g_ocl.clSetKernelArg(k, 0, sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1, sizeof(int),    &W);
        g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &ms->d_row_ptr);
        g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &ms->d_neighbors);
        g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &g_ocl_work.d_tmp1);
        g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &g_ocl_work.d_tmp2);
        size_t lsz = 256, gsz = ocl_round_up((size_t)N * (size_t)W, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    err |= ocl_enqueue_gemm(N, W, W, g_ocl_work.d_tmp2, wb[6], wb[7], g_ocl_work.d_h, 3);
    err |= ocl_enqueue_layernorm(N, W, g_ocl_work.d_h, wb[8], wb[9], g_ocl_work.d_tmp1);
    err |= ocl_enqueue_gemm(N, 4 * W, W, g_ocl_work.d_tmp1,    wb[10], wb[11], g_ocl_work.d_mlp_mid, 2);
    err |= ocl_enqueue_gemm(N, W, 4 * W, g_ocl_work.d_mlp_mid, wb[12], wb[13], g_ocl_work.d_h,       3);
    err |= ocl_enqueue_layernorm(N, W, g_ocl_work.d_h, wb[14], wb[15], g_ocl_work.d_tmp1);
    err |= ocl_enqueue_gemm(N, W, W, g_ocl_work.d_tmp1, wb[16], wb[17], g_ocl_work.d_tmp2,    1);
    err |= ocl_enqueue_gemm(N, 3, W, g_ocl_work.d_tmp2, wb[18], wb[19], g_ocl_work.d_dir_out, 0);

    size_t lsz_s = 128, gsz_s = 128;
    if (N_cloth > 0) {
        int P = (N_cloth >= 512) ? 32 : 1;
        if (P > N_cloth) P = N_cloth;
        int v0 = 0, v1 = N_cloth, out_off = 0, ls_off = 0;
        {
            cl_kernel k = g_ocl.k_pool_part;
            g_ocl.clSetKernelArg(k, 0, sizeof(int),    &v0);
            g_ocl.clSetKernelArg(k, 1, sizeof(int),    &v1);
            g_ocl.clSetKernelArg(k, 2, sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 3, sizeof(int),    &P);
            g_ocl.clSetKernelArg(k, 4, sizeof(int),    &out_off);
            g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &g_ocl_work.d_tmp1);
            g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &g_ocl_work.d_pool_part);
            size_t gsz = (size_t)P * 128;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz_s, 0, NULL, NULL);
        }
        {
            cl_kernel k = g_ocl.k_pool_scale_final;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N_cloth);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &P);
            g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &out_off);
            g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &ls_off);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_pool_part);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[20]);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[21]);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[22]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[23]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_log_scale_in);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_log_scale_out);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_scale_exp);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_s, &lsz_s, 0, NULL, NULL);
        }
    }
    if (N > N_cloth) {
        int N_tet = N - N_cloth;
        int P = (N_tet >= 512) ? 32 : 1;
        if (P > N_tet) P = N_tet;
        int v0 = N_cloth, v1 = N, out_off = 32 * W, ls_off = 3;
        {
            cl_kernel k = g_ocl.k_pool_part;
            g_ocl.clSetKernelArg(k, 0, sizeof(int),    &v0);
            g_ocl.clSetKernelArg(k, 1, sizeof(int),    &v1);
            g_ocl.clSetKernelArg(k, 2, sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 3, sizeof(int),    &P);
            g_ocl.clSetKernelArg(k, 4, sizeof(int),    &out_off);
            g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &g_ocl_work.d_tmp1);
            g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &g_ocl_work.d_pool_part);
            size_t gsz = (size_t)P * 128;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz_s, 0, NULL, NULL);
        }
        {
            cl_kernel k = g_ocl.k_pool_scale_final;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N_tet);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &W);
            g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &P);
            g_ocl.clSetKernelArg(k, 3,  sizeof(int),    &out_off);
            g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &ls_off);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_pool_part);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &wb[20]);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &wb[21]);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &wb[22]);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &wb[23]);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_log_scale_in);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_log_scale_out);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_scale_exp);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_s, &lsz_s, 0, NULL, NULL);
        }
    }
    return err;
}

/* Single-workgroup GPU Body-level pairwise intersection-box broadphase (+ optional fused hash clear!) */
static cl_int ocl_enqueue_body_aabb_mark(
    NedoOclMeshSlot *ms, cl_mem d_pos0, int has_pos1, cl_mem d_pos1,
    float margin, cl_mem d_body_icount, cl_mem d_body_ibox, cl_mem d_any_active,
    cl_mem d_flag_in, int cond, int do_prep_clear, int v_hsz, int e_hsz
) {
    int N = ms->N;
    int B_total = g_ocl_work.no_self_num_bodies + 1;
    int has_self0 = g_ocl_work.no_self_has_zero;
    cl_mem sm_buf = ms->d_surf_mask ? ms->d_surf_mask : ms->d_pinned;
    cl_mem p1_buf = has_pos1 ? d_pos1 : d_pos0;
    cl_kernel k = g_ocl.k_body_aabb_build_mark;
    g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
    g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &B_total);
    g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &has_self0);
    g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_pos0);
    g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &has_pos1);
    g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &p1_buf);
    g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &sm_buf);
    g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_no_self_body);
    g_ocl.clSetKernelArg(k, 8,  sizeof(float),  &margin);
    g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &d_body_icount);
    g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &d_body_ibox);
    g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &d_any_active);
    g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &d_flag_in);
    g_ocl.clSetKernelArg(k, 13, sizeof(int),    &cond);
    g_ocl.clSetKernelArg(k, 14, sizeof(int),    &do_prep_clear);
    g_ocl.clSetKernelArg(k, 15, sizeof(int),    &v_hsz);
    g_ocl.clSetKernelArg(k, 16, sizeof(int),    &e_hsz);
    g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &g_ocl_work.d_sc_ref);
    g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &g_ocl_work.d_sc_counts);
    g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &g_ocl_work.d_v_head);
    g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &g_ocl_work.d_e_head);
    size_t lsz = 256, gsz = 256;
    return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
}

/* Zero-sync fused GPU self-contact detection (Pairwise Shared-Mem + OGC Safe-Radius or Spatial Hash) */
static cl_int ocl_enqueue_detect_sc_async(
    NedoOclMeshSlot *ms, cl_mem d_ref_pos, float query_radius, float max_axis_ext, float mean_axis_ext,
    float dat_gamma, int use_ogc, cl_mem d_flag_in, int cond
) {
    if (ms->num_faces <= 0 || query_radius <= 0.0f) return CL_SUCCESS;
    int N = ms->N, F = ms->num_faces, E = ms->num_edges;
    int mp = g_ocl_work.max_sc_pairs;
    cl_int err = CL_SUCCESS;

    float det_r = query_radius + 2.0e-6f;
    float cell_vt = det_r * 2.0f;
    if (mean_axis_ext * 1.1f > cell_vt) cell_vt = mean_axis_ext * 1.1f;
    if (cell_vt < 0.008f) cell_vt = 0.008f;
    float inv_cell_vt = 1.0f / cell_vt;
    /* AC9: use a local length bound in the detector. The cell size only controls fill. */
    float ee_pad = det_r;
    float cell_ee = fmaxf(0.006f, mean_axis_ext * 0.95f + 0.65f * det_r);
    float inv_cell_ee = 1.0f / cell_ee;

    uint32_t v_hsz = 1024u;
    while (v_hsz < (uint32_t)(N * 2 + 16) && v_hsz < (1u << 20)) v_hsz <<= 1;
    uint32_t v_mask = v_hsz - 1u;
    uint32_t e_hsz = 1024u;
    while (e_hsz < (uint32_t)((E > 0 ? E : 1) * 2 + 16) && e_hsz < (1u << 20)) e_hsz <<= 1;
    uint32_t e_mask = e_hsz - 1u;
    cl_mem e_buf = ms->d_edges ? ms->d_edges : ms->d_faces;

    int do_no_self = (g_ocl_work.no_self_active && g_ocl_work.no_self_mesh_id == ms->mesh_id &&
                      g_ocl_work.no_self_n == N && g_ocl_work.d_no_self_body != NULL) ? 1 : 0;
    int use_body_bp = (do_no_self && g_ocl_work.no_self_num_bodies >= 1 &&
                       (g_ocl_work.no_self_num_bodies + 1) <= 256) ? 1 : 0;
    cl_mem nsb_buf = do_no_self ? g_ocl_work.d_no_self_body : ms->d_faces;

    /* Fast path: pure contiguous multi-body soft bodies use 2-kernel workgroup shared-memory narrowphase (zero hash!). */
    if (use_body_bp && !g_ocl_work.no_self_has_zero &&
        g_ocl_work.pair_bp_valid &&
        g_ocl_work.pair_bp_mesh_id == ms->mesh_id &&
        g_ocl_work.pair_bp_geom_version == ms->geom_version &&
        g_ocl_work.d_body_ranges != NULL) {
        int B_total = g_ocl_work.no_self_num_bodies + 1;
        int max_bp = 4096;
        cl_mem sm_buf = ms->d_surf_mask ? ms->d_surf_mask : ms->d_pinned;
        {
            float ogc_gamma_half = 0.5f * dat_gamma;
            float ogc_min_r = ogc_gamma_half * query_radius;
            float ogc_edge_pad = max_axis_ext;
            cl_mem ogc_buf = g_ocl_work.d_ogc_r ? g_ocl_work.d_ogc_r : g_ocl_work.d_sc_ref;
            cl_kernel k = g_ocl.k_body_pair_bp;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &B_total);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_ref_pos);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &sm_buf);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_no_self_body);
            g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &det_r);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_sc_ref);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_work.d_pair_ab);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &g_ocl_work.d_pair_ibox);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_pair_count);
            g_ocl.clSetKernelArg(k, 11, sizeof(int),    &max_bp);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &d_flag_in);
            g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &g_ocl_work.d_sc_overflow);
            g_ocl.clSetKernelArg(k, 14, sizeof(int),    &cond);
            g_ocl.clSetKernelArg(k, 15, sizeof(int),    &use_ogc);
            g_ocl.clSetKernelArg(k, 16, sizeof(float),  &ogc_min_r);
            g_ocl.clSetKernelArg(k, 17, sizeof(float),  &ogc_gamma_half);
            g_ocl.clSetKernelArg(k, 18, sizeof(float),  &ogc_edge_pad);
            g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &ogc_buf);
            size_t lsz = 256, gsz = 256;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        {
            cl_kernel k = g_ocl.k_body_pair_np;
            cl_mem vtf_buf = ms->d_vt_filter ? ms->d_vt_filter : ms->d_faces;
            cl_mem eef_buf = ms->d_ee_filter ? ms->d_ee_filter : ms->d_faces;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &F);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &E);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_ref_pos);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &sm_buf);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &ms->d_faces);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &e_buf);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_body_ranges);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_pair_ab);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_work.d_pair_ibox);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &g_ocl_work.d_pair_count);
            g_ocl.clSetKernelArg(k, 10, sizeof(int),    &ms->num_vt_filter);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &vtf_buf);
            g_ocl.clSetKernelArg(k, 12, sizeof(int),    &ms->num_ee_filter);
            g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &eef_buf);
            g_ocl.clSetKernelArg(k, 14, sizeof(float),  &det_r);
            g_ocl.clSetKernelArg(k, 15, sizeof(int),    &mp);
            g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &g_ocl_work.d_vt_v);
            g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &g_ocl_work.d_vt_f);
            g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &g_ocl_work.d_ee_a);
            g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &g_ocl_work.d_ee_b);
            g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &g_ocl_work.d_sc_counts);
            g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem), &d_flag_in);
            g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &g_ocl_work.d_sc_overflow);
            g_ocl.clSetKernelArg(k, 23, sizeof(int),    &cond);
            size_t lsz = 64, gsz = 64 * 64;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        return err;
    }

    /* 1. Fused Body-AABB pairwise intersection-box broadphase + sc_ref copy + counts/hash clear */
    int fused_clear = (use_body_bp && N <= 16384 && v_hsz <= 32768u && e_hsz <= 32768u) ? 1 : 0;
    if (use_body_bp) {
        err |= ocl_enqueue_body_aabb_mark(
            ms, d_ref_pos, 0, d_ref_pos, det_r,
            g_ocl_work.d_sc_body_icount, g_ocl_work.d_sc_body_ibox,
            g_ocl_work.d_sc_body_any, d_flag_in, cond, fused_clear, (int)v_hsz, (int)e_hsz
        );
    }
    if (!fused_clear) {
        cl_kernel k = g_ocl.k_sc_prep_clear;
        int vh = (int)v_hsz, eh = (int)e_hsz;
        int mx = N > vh ? N : vh;
        if (eh > mx) mx = eh;
        g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &vh);
        g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &eh);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_ref_pos);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_sc_ref);
        g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
        g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_v_head);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_e_head);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &d_flag_in);
        g_ocl.clSetKernelArg(k, 9,  sizeof(int),    &cond);
        g_ocl.clSetKernelArg(k, 10, sizeof(int),    &use_body_bp);
        g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_sc_body_any);
        size_t lsz = 256, gsz = ocl_round_up((size_t)mx, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    /* 2. Fused insert active surface verts + active edges + precompute edge AABBs */
    {
        cl_kernel k = g_ocl.k_sc_insert_all;
        int mx = N > E ? N : E;
        cl_mem sm_buf = ms->d_surf_mask ? ms->d_surf_mask : ms->d_pinned;
        g_ocl.clSetKernelArg(k, 0,  sizeof(int),      &N);
        g_ocl.clSetKernelArg(k, 1,  sizeof(int),      &E);
        g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem),   &d_ref_pos);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem),   &sm_buf);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem),   &e_buf);
        g_ocl.clSetKernelArg(k, 5,  sizeof(float),    &inv_cell_vt);
        g_ocl.clSetKernelArg(k, 6,  sizeof(uint32_t), &v_mask);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem),   &g_ocl_work.d_v_head);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem),   &g_ocl_work.d_v_next);
        g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem),   &g_ocl_work.d_v_cell);
        g_ocl.clSetKernelArg(k, 10, sizeof(float),    &inv_cell_ee);
        g_ocl.clSetKernelArg(k, 11, sizeof(uint32_t), &e_mask);
        g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem),   &g_ocl_work.d_e_head);
        g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem),   &g_ocl_work.d_e_next);
        g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem),   &g_ocl_work.d_e_cell);
        g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem),   &g_ocl_work.d_e_boxes);
        g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem),   &d_flag_in);
        g_ocl.clSetKernelArg(k, 17, sizeof(int),      &cond);
        g_ocl.clSetKernelArg(k, 18, sizeof(int),      &do_no_self);
        g_ocl.clSetKernelArg(k, 19, sizeof(int),      &use_body_bp);
        g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem),   &nsb_buf);
        g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem),   &g_ocl_work.d_sc_body_icount);
        g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem),   &g_ocl_work.d_sc_body_ibox);
        g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem),   &g_ocl_work.d_sc_body_any);
        size_t lsz = 128, gsz = ocl_round_up((size_t)mx, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    /* 3. Fused parallel VT + EE narrow detect (1 launch runs both concurrently across SMs!) */
    {
        cl_kernel k = g_ocl.k_sc_detect_all;
        cl_mem vtf_buf = ms->d_vt_filter ? ms->d_vt_filter : ms->d_faces;
        cl_mem eef_buf = ms->d_ee_filter ? ms->d_ee_filter : ms->d_faces;
        int tot_fe = F + E;
        g_ocl.clSetKernelArg(k, 0,  sizeof(int),      &F);
        g_ocl.clSetKernelArg(k, 1,  sizeof(int),      &E);
        g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem),   &d_ref_pos);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem),   &ms->d_faces);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem),   &e_buf);
        g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem),   &g_ocl_work.d_v_head);
        g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem),   &g_ocl_work.d_v_next);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem),   &g_ocl_work.d_v_cell);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem),   &g_ocl_work.d_e_head);
        g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem),   &g_ocl_work.d_e_next);
        g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem),   &g_ocl_work.d_e_cell);
        g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem),   &g_ocl_work.d_e_boxes);
        g_ocl.clSetKernelArg(k, 12, sizeof(int),      &ms->num_vt_filter);
        g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem),   &vtf_buf);
        g_ocl.clSetKernelArg(k, 14, sizeof(int),      &ms->num_ee_filter);
        g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem),   &eef_buf);
        g_ocl.clSetKernelArg(k, 16, sizeof(float),    &det_r);
        g_ocl.clSetKernelArg(k, 17, sizeof(float),    &inv_cell_vt);
        g_ocl.clSetKernelArg(k, 18, sizeof(float),    &ee_pad);
        g_ocl.clSetKernelArg(k, 19, sizeof(float),    &inv_cell_ee);
        g_ocl.clSetKernelArg(k, 20, sizeof(uint32_t), &v_mask);
        g_ocl.clSetKernelArg(k, 21, sizeof(uint32_t), &e_mask);
        g_ocl.clSetKernelArg(k, 22, sizeof(int),      &mp);
        g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem),   &g_ocl_work.d_vt_v);
        g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem),   &g_ocl_work.d_vt_f);
        g_ocl.clSetKernelArg(k, 25, sizeof(cl_mem),   &g_ocl_work.d_ee_a);
        g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem),   &g_ocl_work.d_ee_b);
        g_ocl.clSetKernelArg(k, 27, sizeof(cl_mem),   &g_ocl_work.d_sc_counts);
        g_ocl.clSetKernelArg(k, 28, sizeof(cl_mem),   &d_flag_in);
        g_ocl.clSetKernelArg(k, 29, sizeof(cl_mem),   &g_ocl_work.d_sc_overflow);
        g_ocl.clSetKernelArg(k, 30, sizeof(int),      &cond);
        g_ocl.clSetKernelArg(k, 31, sizeof(int),      &do_no_self);
        g_ocl.clSetKernelArg(k, 32, sizeof(cl_mem),   &nsb_buf);
        g_ocl.clSetKernelArg(k, 33, sizeof(int),      &use_body_bp);
        g_ocl.clSetKernelArg(k, 34, sizeof(cl_mem),   &g_ocl_work.d_sc_body_icount);
        g_ocl.clSetKernelArg(k, 35, sizeof(cl_mem),   &g_ocl_work.d_sc_body_ibox);
        g_ocl.clSetKernelArg(k, 36, sizeof(cl_mem),   &g_ocl_work.d_sc_body_any);
        size_t lsz = 128, gsz = ocl_round_up((size_t)F + (size_t)E * 16, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    return err;
}

/* Zero-sync fused 3-kernel DAT pass for prediction (d_flag_in -> d_flag_out, zero race!) */
/* All kernel launches use the same in-order queue. Only pairs for which
 * the static plane actually reduced motion need a second, relative test. */
static cl_int ocl_enqueue_dat_recover(NedoOclMeshSlot *ms, cl_mem current, float radius,
                                      cl_mem flag_in, int cond) {
    cl_kernel k = g_ocl.k_dat_recover;
    cl_mem e = ms->d_edges ? ms->d_edges : ms->d_faces;
    cl_int err = g_ocl.clSetKernelArg(k, 0, sizeof(int), &ms->N);
    err |= g_ocl.clSetKernelArg(k, 1, sizeof(int), &g_ocl_work.max_sc_pairs);
    err |= g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &g_ocl_work.d_sc_counts);
    err |= g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &g_ocl_work.d_vt_v);
    err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &g_ocl_work.d_vt_f);
    err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &g_ocl_work.d_ee_a);
    err |= g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &g_ocl_work.d_ee_b);
    err |= g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &current);
    err |= g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &g_ocl_work.d_dat_disp);
    err |= g_ocl.clSetKernelArg(k, 9, sizeof(cl_mem), &ms->d_faces);
    err |= g_ocl.clSetKernelArg(k,10, sizeof(cl_mem), &e);
    err |= g_ocl.clSetKernelArg(k,11, sizeof(cl_mem), &g_ocl_work.d_sc_ref);
    err |= g_ocl.clSetKernelArg(k,12, sizeof(float), &radius);
    err |= g_ocl.clSetKernelArg(k,13, sizeof(cl_mem), &g_ocl_work.d_dat_frac);
    err |= g_ocl.clSetKernelArg(k,14, sizeof(cl_mem), &flag_in);
    err |= g_ocl.clSetKernelArg(k,15, sizeof(int), &cond);
    size_t lsz = 128, gsz = 1024;
    return err | g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
}

static cl_int ocl_enqueue_dat_pred_async(
    NedoOclMeshSlot *ms, cl_mem d_target, cl_mem d_candidate,
    float query_radius, float gamma, cl_mem d_flag_in, cl_mem d_flag_out, int cond, int use_body_bp, int use_ogc, int sew
) {
    int N = ms->N, F = ms->num_faces, E = ms->num_edges;
    int mp = g_ocl_work.max_sc_pairs;
    cl_mem e_buf = ms->d_edges ? ms->d_edges : ms->d_faces;
    cl_mem nsb_buf = use_body_bp ? g_ocl_work.d_no_self_body : ms->d_faces;
    cl_int err = CL_SUCCESS;
    {
        int mx = N > F ? N : F;
        if (E > mx) mx = E;
        cl_kernel k = g_ocl.k_dat_pred_prep;
        g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &F);
        g_ocl.clSetKernelArg(k, 2,  sizeof(int),    &E);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_target);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &d_candidate);
        g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &ms->d_faces);
        g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &e_buf);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_work.d_v_boxes);
        g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &g_ocl_work.d_f_boxes);
        g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_e_boxes);
        g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_dat_frac);
        g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_sc_counts);
        g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &d_flag_in);
        g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &d_flag_out);
        g_ocl.clSetKernelArg(k, 15, sizeof(int),    &cond);
        size_t lsz = 128, gsz = ocl_round_up((size_t)mx, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    {
        cl_kernel k = g_ocl.k_dat_clip_all;
        g_ocl.clSetKernelArg(k, 0,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
        g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &mp);
        g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_vt_v);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_vt_f);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_ee_a);
        g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_ee_b);
        g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &d_candidate);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &ms->d_faces);
        g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &e_buf);
        g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_v_boxes);
        g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_f_boxes);
        g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_e_boxes);
        g_ocl.clSetKernelArg(k, 13, sizeof(float),  &gamma);
        g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &g_ocl_work.d_dat_frac);
        g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &d_flag_in);
        g_ocl.clSetKernelArg(k, 16, sizeof(int),    &cond);
        cl_mem mate = sew ? ms->d_seam_mate : ms->d_faces;
        err |= g_ocl.clSetKernelArg(k, 17, sizeof(int), &N);
        err |= g_ocl.clSetKernelArg(k, 18, sizeof(int), &sew);
        err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &mate);
        size_t lsz = 128, gsz = 4096;
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        if (!use_body_bp) err |= ocl_enqueue_dat_recover(ms, d_candidate, .5f*gamma*query_radius, d_flag_in, cond);
    }
    {
        cl_mem ogc_buf = (use_ogc && g_ocl_work.d_ogc_r) ? g_ocl_work.d_ogc_r : g_ocl_work.d_sc_ref;
        cl_kernel k = g_ocl.k_dat_apply_pred;
        g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &g_ocl_work.d_sc_ref);
        g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &d_candidate);
        g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
        g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_dat_frac);
        g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &query_radius);
        g_ocl.clSetKernelArg(k, 6,  sizeof(float),  &gamma);
        g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &d_flag_in);
        g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &d_flag_out);
        g_ocl.clSetKernelArg(k, 9,  sizeof(int),    &cond);
        g_ocl.clSetKernelArg(k, 10, sizeof(int),    &use_body_bp);
        g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &nsb_buf);
        g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_pred_body_active);
        g_ocl.clSetKernelArg(k, 13, sizeof(int),    &use_ogc);
        g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &ogc_buf);
        size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    return err;
}

static cl_int ocl_enqueue_body_query_gpu(int N, cl_mem d_sim_pos, float substep_alpha, float inv_substeps,
    float cull_radius, float body_radius, int active_count, int single_hit, cl_mem pts, cl_mem disp, cl_mem nrm) {
    NedoOclColliderBVH *s_col = NULL;
    NedoOclColliderBVH *d_col = NULL;
    if (g_ocl_col_static.active) {
        s_col = &g_ocl_col_static;
        d_col = g_ocl_col.active ? &g_ocl_col : NULL;
    } else if (g_ocl_col.active && g_ocl_col.is_static) {
        s_col = &g_ocl_col;
        d_col = NULL;
    } else if (g_ocl_col.active) {
        s_col = NULL;
        d_col = &g_ocl_col;
    }
    NedoOclColliderBVH *fb = s_col ? s_col : d_col;
    if (!fb) return CL_SUCCESS;
    int has_static = (s_col != NULL) ? 1 : 0;
    int has_dyn = (d_col != NULL) ? 1 : 0;
    int dyn_is_static = (d_col != NULL && d_col->is_static) ? 1 : 0;
    NedoOclColliderBVH *sr = s_col ? s_col : fb;
    NedoOclColliderBVH *dr = d_col ? d_col : fb;
    int has_sdf = (s_col != NULL && s_col->sdf_active &&
                   (g_ocl.use_img3d ? (s_col->d_sdf_img != NULL) : (s_col->d_sdf_buf != NULL))) ? 1 : 0;
    cl_mem sdf_arg = g_ocl.use_img3d
        ? (has_sdf ? s_col->d_sdf_img : g_ocl.d_sdf_img_dummy)
        : (has_sdf ? s_col->d_sdf_buf : fb->d_node_lo);
    int sdf_nx = has_sdf ? s_col->sdf_nx : 1;
    int sdf_ny = has_sdf ? s_col->sdf_ny : 1;
    int sdf_nz = has_sdf ? s_col->sdf_nz : 1;
    float sdf_lo_invh[4] = {
        has_sdf ? s_col->sdf_lo[0] : 0.0f,
        has_sdf ? s_col->sdf_lo[1] : 0.0f,
        has_sdf ? s_col->sdf_lo[2] : 0.0f,
        (has_sdf && s_col->sdf_h > 0.0f) ? (1.0f / s_col->sdf_h) : 1.0f
    };
    float sdf_pad = has_sdf ? s_col->sdf_pad : 0.0f;

    cl_kernel k = g_ocl.k_body_bvh_query;
    g_ocl.clSetKernelArg(k, 0,  sizeof(int),       &N);
    g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem),    &d_sim_pos);
    g_ocl.clSetKernelArg(k, 2,  sizeof(int),       &has_static);
    g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem),    &sr->d_curr_verts);
    g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem),    &sr->d_tris);
    g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem),    &sr->d_node_lo);
    g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem),    &sr->d_node_hi);
    g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem),    &sr->d_node_lr);
    g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem),    &sr->d_node_skip);
    g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem),    &sr->d_tri_order);
    g_ocl.clSetKernelArg(k, 10, sizeof(int),       &has_sdf);
    g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem),    &sdf_arg);
    g_ocl.clSetKernelArg(k, 12, sizeof(int),       &sdf_nx);
    g_ocl.clSetKernelArg(k, 13, sizeof(int),       &sdf_ny);
    g_ocl.clSetKernelArg(k, 14, sizeof(int),       &sdf_nz);
    g_ocl.clSetKernelArg(k, 15, sizeof(float) * 4, sdf_lo_invh);
    g_ocl.clSetKernelArg(k, 16, sizeof(float),     &sdf_pad);
    g_ocl.clSetKernelArg(k, 17, sizeof(int),       &has_dyn);
    g_ocl.clSetKernelArg(k, 18, sizeof(int),       &dyn_is_static);
    g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem),    &dr->d_prev_verts);
    g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem),    &dr->d_curr_verts);
    g_ocl.clSetKernelArg(k, 21, sizeof(cl_mem),    &dr->d_tris);
    g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem),    &dr->d_node_lo);
    g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem),    &dr->d_node_hi);
    g_ocl.clSetKernelArg(k, 24, sizeof(cl_mem),    &dr->d_node_lr);
    g_ocl.clSetKernelArg(k, 25, sizeof(cl_mem),    &dr->d_node_skip);
    g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem),    &dr->d_tri_order);
    g_ocl.clSetKernelArg(k, 27, sizeof(float),     &substep_alpha);
    g_ocl.clSetKernelArg(k, 28, sizeof(float),     &inv_substeps);
    g_ocl.clSetKernelArg(k, 29, sizeof(float),     &cull_radius);
    g_ocl.clSetKernelArg(k, 30, sizeof(float),     &body_radius);
    g_ocl.clSetKernelArg(k, 31, sizeof(cl_mem),    &pts);
    g_ocl.clSetKernelArg(k, 32, sizeof(cl_mem),    &disp);
    g_ocl.clSetKernelArg(k, 33, sizeof(cl_mem),    &nrm);
    g_ocl.clSetKernelArg(k, 34, sizeof(int),       &active_count);
    g_ocl.clSetKernelArg(k, 35, sizeof(int),       &single_hit);
    size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
    return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
}

static cl_int ocl_enqueue_iterations(
    NedoOclMeshSlot *ms,
    int iterations, int N, int N_cloth, int W,
    int num_cloth_faces, int num_hinges, int num_tets, int num_stitches,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    float stitch_stiffness,
    float tet_mu, float tet_lam,
    float dt, const float *gravity_vec,
    const float *wind_dir, float wind_strength,
    int active_col, float body_radius, float body_stiffness, float friction, float friction_eps,
    int enable_sc, int enable_dat, float sc_radius, float sc_stiffness, float sc_friction,
    float query_radius, float max_edge, float mean_edge, float dat_gamma, float edge_eps,
    int use_body_bp, int use_ogc, int reuse_contacts,
    int has_pin_targets, float pin_alpha,
    cl_mem d_current_buf, cl_mem d_last_grad_buf, cl_mem d_last_upd_buf,
    cl_mem *ls_in_out, cl_mem *ls_scratch_out
) {
    float inv_dt2 = 1.0f / (dt * dt);
    float gx = gravity_vec[0], gy = gravity_vec[1], gz = gravity_vec[2];
    float wx = wind_dir ? wind_dir[0] : 0.0f, wy = wind_dir ? wind_dir[1] : 0.0f, wz = wind_dir ? wind_dir[2] : 0.0f;
    int do_wind = (num_cloth_faces > 0 && wind_strength != 0.0f && (wx*wx + wy*wy + wz*wz) > 1e-10f) ? 1 : 0;
    float wind_coeff = wind_strength * (0.5f / 3.0f);
    float eps = friction_eps * dt;
    float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    float eff_body_stiff = (active_col > 0) ? body_stiffness : 0.0f;
    int mp = g_ocl_work.max_sc_pairs;

    cl_mem ls_in = *ls_in_out, ls_out = *ls_scratch_out;
    cl_int err = CL_SUCCESS;

    for (int it = 0; it < iterations; ++it) {
        /* 1. Vertex + body collider grad (per-vertex mass-adaptive body stiffness!) */
        {
            cl_kernel k = g_ocl.k_vertex_grad;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &g_ocl_work.d_candidate);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_inertial);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &d_current_buf);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &ms->d_mass);
            g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &inv_dt2);
            g_ocl.clSetKernelArg(k, 6,  sizeof(float),  &gx);
            g_ocl.clSetKernelArg(k, 7,  sizeof(float),  &gy);
            g_ocl.clSetKernelArg(k, 8,  sizeof(float),  &gz);
            g_ocl.clSetKernelArg(k, 9,  sizeof(int),    &active_col);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_body_pts);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_body_disp);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_body_nrm);
            g_ocl.clSetKernelArg(k, 13, sizeof(float),  &body_radius);
            g_ocl.clSetKernelArg(k, 14, sizeof(float),  &eff_body_stiff);
            g_ocl.clSetKernelArg(k, 15, sizeof(float),  &friction);
            g_ocl.clSetKernelArg(k, 16, sizeof(float),  &eps);
            g_ocl.clSetKernelArg(k, 17, sizeof(float),  &inv_eps);
            int do_grab = (g_ocl_work.grab_active && g_ocl_work.grab_mesh_id == ms->mesh_id && g_ocl_work.d_grab_tgt_k != NULL) ? 1 : 0;
            cl_mem grab_buf = do_grab ? g_ocl_work.d_grab_tgt_k : g_ocl_work.d_candidate;
            g_ocl.clSetKernelArg(k, 18, sizeof(int),    &do_grab);
            g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &grab_buf);
            g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &g_ocl_work.d_grad);
            int has_cuff = g_ocl_work.cuff_mesh_id == ms->mesh_id && g_ocl_work.cuff_n == N && g_ocl_work.d_cuff_mu;
            cl_mem cuff_buf = has_cuff ? g_ocl_work.d_cuff_mu : ms->d_mass;
            err |= g_ocl.clSetKernelArg(k, 21, sizeof(int), &has_cuff);
            err |= g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &cuff_buf);
            err |= g_ocl.clSetKernelArg(k, 23, sizeof(float), &g_ocl_work.cuff_dynamic);
            size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 2a. Cloth Elasticity + Wind + Stitch grad (runs whenever Cloth faces/hinges/stitches exist) */
        {
            int mx_el = num_cloth_faces > num_hinges ? num_cloth_faces : num_hinges;
            if (num_stitches > mx_el) mx_el = num_stitches;
            if (mx_el > 0) {
                cl_mem f_buf  = ms->d_faces  ? ms->d_faces  : ms->d_tets;
                cl_mem dm_buf = ms->d_dm_inv ? ms->d_dm_inv : ms->d_mass;
                cl_mem ar_buf = ms->d_area   ? ms->d_area   : ms->d_mass;
                cl_mem fm_buf = (ms->has_face_mat && ms->d_cloth_mat) ? ms->d_cloth_mat : ar_buf;
                cl_mem h_buf  = ms->d_hinges ? ms->d_hinges : f_buf;
                cl_mem bw_buf = ms->d_bend_w ? ms->d_bend_w : ar_buf;
                cl_mem si_buf = ms->d_st_idx ? ms->d_st_idx : f_buf;
                cl_mem sr_buf = ms->d_st_rat ? ms->d_st_rat : ar_buf;
                cl_kernel k = g_ocl.k_cloth_elastic_grad;
                g_ocl.clSetKernelArg(k, 0,  sizeof(cl_mem), &g_ocl_work.d_candidate);
                g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &num_cloth_faces);
                g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &f_buf);
                g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &dm_buf);
                g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &ar_buf);
                g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &cloth_mu);
                g_ocl.clSetKernelArg(k, 6,  sizeof(float),  &cloth_bulk);
                g_ocl.clSetKernelArg(k, 7,  sizeof(float),  &cloth_slope);
                g_ocl.clSetKernelArg(k, 8,  sizeof(int),    &ms->has_face_mat);
                g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &fm_buf);
                g_ocl.clSetKernelArg(k, 10, sizeof(int),    &do_wind);
                g_ocl.clSetKernelArg(k, 11, sizeof(float),  &wx);
                g_ocl.clSetKernelArg(k, 12, sizeof(float),  &wy);
                g_ocl.clSetKernelArg(k, 13, sizeof(float),  &wz);
                g_ocl.clSetKernelArg(k, 14, sizeof(float),  &wind_coeff);
                g_ocl.clSetKernelArg(k, 15, sizeof(int),    &num_hinges);
                g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &h_buf);
                g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &bw_buf);
                g_ocl.clSetKernelArg(k, 18, sizeof(int),    &num_stitches);
                g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &si_buf);
                g_ocl.clSetKernelArg(k, 20, sizeof(cl_mem), &sr_buf);
                g_ocl.clSetKernelArg(k, 21, sizeof(float),  &stitch_stiffness);
                g_ocl.clSetKernelArg(k, 22, sizeof(cl_mem), &g_ocl_work.d_grad);
                int memory = g_ocl_work.bend_mesh_id == ms->mesh_id && num_hinges > 0 &&
                             g_ocl_work.bend_count == num_hinges && g_ocl_work.d_bend_memory;
                cl_mem bend_state = memory ? g_ocl_work.d_bend_memory : g_ocl_work.d_grad;
                float ratio = memory ? g_ocl_work.bend_ratio : 0.f;
                err |= g_ocl.clSetKernelArg(k, 23, sizeof(cl_mem), &bend_state);
                err |= g_ocl.clSetKernelArg(k, 24, sizeof(float), &ratio);
                err |= g_ocl.clSetKernelArg(k, 25, sizeof(int), &it);
                err |= g_ocl.clSetKernelArg(k, 26, sizeof(cl_mem), &ms->d_pos);
                size_t lsz = 128, gsz = ocl_round_up((size_t)mx_el, lsz);
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
        }

        /* 2b. Volumetric 3D Tetrahedral Elasticity grad (runs simultaneously with Cloth in Hybrid Mode!) */
        if (num_tets > 0) {
            cl_mem tl_buf = (ms->has_tet_lame && ms->d_tet_lame) ? ms->d_tet_lame : ms->d_tet_vol;
            cl_kernel k = g_ocl.k_tet_grad;
            g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &g_ocl_work.d_candidate);
            g_ocl.clSetKernelArg(k, 1, sizeof(int),    &num_tets);
            g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &ms->d_tets);
            g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &ms->d_tet_dm);
            g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &ms->d_tet_vol);
            g_ocl.clSetKernelArg(k, 5, sizeof(float),  &tet_mu);
            g_ocl.clSetKernelArg(k, 6, sizeof(float),  &tet_lam);
            g_ocl.clSetKernelArg(k, 7, sizeof(int),    &ms->has_tet_lame);
            g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &tl_buf);
            g_ocl.clSetKernelArg(k, 9, sizeof(cl_mem), &g_ocl_work.d_grad);
            size_t lsz = 128, gsz = ocl_round_up((size_t)num_tets, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 3. Fused zero-sync GPU unified surface contact + friction grad (Cloth<->Cloth, Soft<->Soft, Cloth<->Soft) */
        if (enable_sc && sc_stiffness > 0.0f && ms->num_faces > 0) {
            cl_mem e_buf = ms->d_edges ? ms->d_edges : ms->d_faces;
            cl_kernel k = g_ocl.k_sc_contact_grad_all;
            g_ocl.clSetKernelArg(k, 0,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &mp);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_vt_v);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_vt_f);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_ee_a);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_ee_b);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_candidate);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &d_current_buf);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &ms->d_faces);
            g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &e_buf);
            g_ocl.clSetKernelArg(k, 10, sizeof(float),  &sc_radius);
            g_ocl.clSetKernelArg(k, 11, sizeof(float),  &sc_stiffness);
            g_ocl.clSetKernelArg(k, 12, sizeof(float),  &sc_friction);
            g_ocl.clSetKernelArg(k, 13, sizeof(float),  &eps);
            g_ocl.clSetKernelArg(k, 14, sizeof(float),  &inv_eps);
            g_ocl.clSetKernelArg(k, 15, sizeof(float),  &edge_eps);
            g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &ms->d_mass);
            g_ocl.clSetKernelArg(k, 17, sizeof(float),  &inv_dt2);
            g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &g_ocl_work.d_grad);
            size_t lsz = 128, gsz = 4096;
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        /* 3b. Tiny-patch GPU FEM diagonal descent (replaces neural step for <=8 free-node soft islands) */
        if (g_ocl_work.tiny_diag_active && g_ocl_work.tiny_diag_mesh_id == ms->mesh_id && g_ocl_work.d_tiny_diag != NULL) {
            int do_grab = (g_ocl_work.grab_active && g_ocl_work.grab_mesh_id == ms->mesh_id && g_ocl_work.d_grab_tgt_k != NULL) ? 1 : 0;
            cl_mem grab_buf = do_grab ? g_ocl_work.d_grab_tgt_k : g_ocl_work.d_candidate;
            int has_body = active_col > 0 ? 1 : 0;
            cl_kernel k = g_ocl.k_tet_diag_descent;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &g_ocl_work.d_candidate);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_grad);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_tiny_diag);
            g_ocl.clSetKernelArg(k, 4,  sizeof(int),    &do_grab);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &grab_buf);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &ms->d_pinned);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &ms->d_mass);
            g_ocl.clSetKernelArg(k, 8,  sizeof(int),    &has_body);
            g_ocl.clSetKernelArg(k, 9,  sizeof(float),  &eff_body_stiff);
            g_ocl.clSetKernelArg(k, 10, sizeof(int),    &has_pin_targets);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_pin_prev);
            g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_pin_curr);
            g_ocl.clSetKernelArg(k, 13, sizeof(float),  &pin_alpha);
            size_t lsz = 64, gsz = ocl_round_up((size_t)N, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            continue;
        }

        /* 4. Two-Domain Neural optimizer forward pass (6-warp Mega-Fused W=96 TensorCore or general fallback) */
        err |= ocl_enqueue_network_d1(N, N_cloth, W, ms, g_ocl_work.d_grad, d_last_grad_buf, d_last_upd_buf, ls_in, ls_out);

        /* 5. Fused propose + Motion-AABB DAT + accept + conditional refresh */
        if (enable_sc && enable_dat && ms->num_faces > 0) {
            int F = ms->num_faces, E = ms->num_edges, cond0 = 0;
            cl_mem e_buf = ms->d_edges ? ms->d_edges : ms->d_faces;
            {
                cl_kernel k = g_ocl.k_propose_dat_init;
                g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
                g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &N_cloth);
                g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_candidate);
                g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_dir_out);
                g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_scale_exp);
                g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_raw_grad);
                g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &d_last_grad_buf);
                g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &ms->d_mass);
                g_ocl.clSetKernelArg(k, 8,  sizeof(float),  &inv_dt2);
                g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &ms->d_pinned);
                g_ocl.clSetKernelArg(k, 10, sizeof(int),    &has_pin_targets);
                g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_pin_prev);
                g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_pin_curr);
                g_ocl.clSetKernelArg(k, 13, sizeof(float),  &pin_alpha);
                g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &g_ocl_work.d_dat_disp);
                g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &g_ocl_work.d_v_boxes);
                g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &g_ocl_work.d_dat_frac);
                g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &g_ocl_work.d_flag_b);
                err |= g_ocl.clSetKernelArg(k,18,sizeof(int),&active_col);
                err |= g_ocl.clSetKernelArg(k,19,sizeof(cl_mem),&g_ocl_work.d_body_pts);
                err |= g_ocl.clSetKernelArg(k,20,sizeof(cl_mem),&g_ocl_work.d_body_nrm);
                err |= g_ocl.clSetKernelArg(k,21,sizeof(float),&body_radius);
                size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
            {
                int mx = F > E ? F : E;
                if (mx > 0) {
                    cl_kernel k = g_ocl.k_dat_prim_bounds;
                    g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &F);
                    g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &E);
                    g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_candidate);
                    g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
                    g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &ms->d_faces);
                    g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &e_buf);
                    g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_f_boxes);
                    g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_e_boxes);
                    g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
                    g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &g_ocl_work.d_flag_a);
                    g_ocl.clSetKernelArg(k, 10, sizeof(int),    &cond0);
                    size_t lsz = 128, gsz = ocl_round_up((size_t)mx, lsz);
                    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
                }
            }
            {
                cl_kernel k = g_ocl.k_dat_clip_all;
                g_ocl.clSetKernelArg(k, 0,  sizeof(cl_mem), &g_ocl_work.d_sc_counts);
                g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &mp);
                g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_vt_v);
                g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_vt_f);
                g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_ee_a);
                g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_ee_b);
                g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_candidate);
                g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
                g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &ms->d_faces);
                g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &e_buf);
                g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_v_boxes);
                g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_f_boxes);
                g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &g_ocl_work.d_e_boxes);
                g_ocl.clSetKernelArg(k, 13, sizeof(float),  &dat_gamma);
                g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &g_ocl_work.d_dat_frac);
                g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &g_ocl_work.d_flag_a);
                g_ocl.clSetKernelArg(k, 16, sizeof(int),    &cond0);
                int sew = 0;
                cl_mem mate = ms->d_faces;
                err |= g_ocl.clSetKernelArg(k, 17, sizeof(int), &N);
                err |= g_ocl.clSetKernelArg(k, 18, sizeof(int), &sew);
                err |= g_ocl.clSetKernelArg(k, 19, sizeof(cl_mem), &mate);
                size_t lsz = 128, gsz = 4096;
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
                if (!use_body_bp) err |= ocl_enqueue_dat_recover(ms, g_ocl_work.d_candidate, .5f*dat_gamma*query_radius, g_ocl_work.d_flag_a, 0);
            }
            {
                cl_mem nsb_buf = use_body_bp ? g_ocl_work.d_no_self_body : ms->d_faces;
                cl_mem ogc_buf = (use_ogc && g_ocl_work.d_ogc_r) ? g_ocl_work.d_ogc_r : g_ocl_work.d_sc_ref;
                cl_kernel k = g_ocl.k_dat_apply_accept;
                g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
                g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &g_ocl_work.d_sc_ref);
                g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_candidate);
                g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_dat_disp);
                g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_dat_frac);
                g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &query_radius);
                g_ocl.clSetKernelArg(k, 6,  sizeof(float),  &dat_gamma);
                g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_raw_grad);
                g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &d_last_grad_buf);
                g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &d_last_upd_buf);
                g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_flag_b);
                g_ocl.clSetKernelArg(k, 11, sizeof(int),    &use_body_bp);
                g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &nsb_buf);
                g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &g_ocl_work.d_pred_body_active);
                g_ocl.clSetKernelArg(k, 14, sizeof(int),    &use_ogc);
                g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &ogc_buf);
                size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
                err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
            }
            /* Zero-sync conditional GPU contact refresh if DAT set flag_b[0]=1 (skip last iter when not reusing). */
            if (!ac9_dat_batches && (reuse_contacts || it + 1 < iterations)) {
                err |= ocl_enqueue_detect_sc_async(ms, g_ocl_work.d_candidate, query_radius, max_edge, mean_edge, dat_gamma, use_ogc, g_ocl_work.d_flag_b, 1);
            }
        } else {
            cl_kernel k = g_ocl.k_update_step;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(int),    &N_cloth);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &g_ocl_work.d_candidate);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &g_ocl_work.d_dir_out);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &g_ocl_work.d_scale_exp);
            g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &g_ocl_work.d_raw_grad);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &ms->d_mass);
            g_ocl.clSetKernelArg(k, 7,  sizeof(float),  &inv_dt2);
            g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &ms->d_pinned);
            g_ocl.clSetKernelArg(k, 9,  sizeof(int),    &has_pin_targets);
            g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &g_ocl_work.d_pin_prev);
            g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &g_ocl_work.d_pin_curr);
            g_ocl.clSetKernelArg(k, 12, sizeof(float),  &pin_alpha);
            g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &d_last_grad_buf);
            g_ocl.clSetKernelArg(k, 14, sizeof(cl_mem), &d_last_upd_buf);
            size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }

        cl_mem tmp_ls = ls_in; ls_in = ls_out; ls_out = tmp_ls;
    }

    *ls_in_out = ls_in;
    *ls_scratch_out = ls_out;
    return err;
}

static void ocl_invalidate_mesh_aux(uint64_t mesh_id) {
    if (g_ocl_work.bend_mesh_id == mesh_id) {
        g_ocl_work.bend_mesh_id = 0;
        ocl_release_cl_buf(&g_ocl_work.d_bend_memory, &g_ocl_work.cap_bend_memory);
        ocl_release_cl_buf(&g_ocl_work.d_bend_backup, &g_ocl_work.cap_bend_backup);
    }
    if (mesh_id == 0) return;
    if (g_ocl_work.sc_owner_mesh == mesh_id) {
        g_ocl_work.sc_owner_mesh = 0;
        g_ocl_work.sc_owner_state = 0;
    }
    if (g_ocl_work.limit_mesh_id == mesh_id) {
        g_ocl_work.limit_mesh_id = 0;
        ocl_release_cl_buf(&g_ocl_work.d_limit, &g_ocl_work.cap_limit);
    }
    if (g_ocl_work.cuff_mesh_id == mesh_id) {
        g_ocl_work.cuff_mesh_id = 0;
        g_ocl_work.cuff_n = 0;
        ocl_release_cl_buf(&g_ocl_work.d_cuff_mu, &g_ocl_work.cap_cuff_mu);
    }
    if (g_ocl_work.grab_mesh_id == mesh_id) {
        g_ocl_work.grab_mesh_id = 0;
        g_ocl_work.grab_active = 0;
    }
    if (g_ocl_work.tiny_diag_mesh_id == mesh_id) {
        g_ocl_work.tiny_diag_mesh_id = 0;
        g_ocl_work.tiny_diag_active = 0;
    }
    if (g_ocl_work.no_self_mesh_id == mesh_id) {
        g_ocl_work.no_self_mesh_id = 0;
        g_ocl_work.no_self_geom_version = 0;
        g_ocl_work.no_self_n = 0;
        g_ocl_work.no_self_active = 0;
        g_ocl_work.no_self_num_bodies = 0;
        g_ocl_work.no_self_has_zero = 0;
    }
    if (g_ocl_work.pair_bp_mesh_id == mesh_id) {
        g_ocl_work.pair_bp_mesh_id = 0;
        g_ocl_work.pair_bp_geom_version = 0;
        g_ocl_work.pair_bp_valid = 0;
        g_ocl_work.ogc_valid = 0;
    }
}

static NedoOclMeshSlot *ocl_sync_mesh_slot(
    uint64_t mesh_id, uint64_t geom_version,
    int N, int num_cloth_verts, int num_cloth_faces, int num_neighbors,
    int num_faces, int num_edges, int num_hinges, int num_stitches, int num_tets,
    int num_vt_filter, int num_ee_filter,
    const float *mass, const uint8_t *pinned,
    const int32_t *neighbors, const int32_t *row_ptr,
    const int32_t *faces, const int32_t *edges,
    const int64_t *vt_filter, const int64_t *ee_filter,
    const float *dm_inv, const float *area, const float *cloth_face_mat,
    const int32_t *hinges, const float *bending_weight,
    const int32_t *stitch_indices, const float *stitch_ratios,
    const int32_t *tets, const float *tet_dm_inv, const float *tet_volume, const float *tet_lame
) {
    if (N <= 0 || num_neighbors < 0 || (num_neighbors > 0 && !neighbors) ||
        !mass || !pinned || !row_ptr) {
        return NULL;
    }
    int has_fm = (cloth_face_mat != NULL && num_cloth_faces > 0) ? 1 : 0;
    int has_tl = (tet_lame != NULL && num_tets > 0) ? 1 : 0;
    size_t est_bytes = ocl_estimate_mesh_bytes(
        N, num_cloth_faces, num_neighbors,
        num_faces, num_edges, num_hinges, num_stitches, num_tets,
        num_vt_filter, num_ee_filter, has_fm, has_tl, 1
    );
    NedoOclMeshSlot *ms = ocl_get_mesh_slot_ex(mesh_id, est_bytes);
    if (!ms) return NULL;
    if (ms->mesh_id != mesh_id || ms->N != N || ms->num_cloth_verts != num_cloth_verts ||
        ms->num_cloth_faces != num_cloth_faces || ms->num_neighbors != num_neighbors ||
        ms->num_faces != num_faces || ms->num_edges != num_edges || ms->num_hinges != num_hinges ||
        ms->num_stitches != num_stitches || ms->num_tets != num_tets ||
        ms->num_vt_filter != num_vt_filter || ms->num_ee_filter != num_ee_filter ||
        ms->has_face_mat != has_fm || ms->has_tet_lame != has_tl ||
        ms->geom_version != geom_version || geom_version == 0) {
        if (ms->mesh_id != mesh_id || ms->N != N) {
            ms->mesh_id = 0;
            ms->state_version = 0;
            ms->state_vram_only = 0;
            ms->ls_which = 0;
        }
        ms->geom_version = 0; /* Partial upload must never match a prior geometry version. */
        if (!ocl_upload_static(&ms->d_pinned,    &ms->cap_pinned,    pinned,    (size_t)N * sizeof(uint8_t))) return NULL;
        if (!ocl_upload_static(&ms->d_neighbors, &ms->cap_neighbors, neighbors, (size_t)num_neighbors * sizeof(int32_t))) return NULL;
        if (!ocl_upload_static(&ms->d_row_ptr,   &ms->cap_row_ptr,   row_ptr,   (size_t)(N + 1) * sizeof(int32_t))) return NULL;
        if (!ocl_upload_static(&ms->d_mass,      &ms->cap_mass,      mass,      (size_t)N * sizeof(float))) return NULL;

        /* Surface mask: only vertices belonging to at least one collision surface triangle enter VT hash */
        uint8_t *sm = (uint8_t *)malloc((size_t)(N > 0 ? N : 1));
        if (!sm) return NULL;
        if (num_faces > 0 && faces) {
            memset(sm, 0, (size_t)N);
            for (int f = 0; f < num_faces * 3; ++f) {
                int vi = faces[f];
                if (vi >= 0 && vi < N) sm[vi] = 1;
            }
        } else {
            memset(sm, 1, (size_t)N);
        }
        int sm_ok = ocl_upload_ro(&ms->d_surf_mask, &ms->cap_surf_mask, sm, (size_t)N * sizeof(uint8_t), CL_TRUE);
        free(sm);
        if (!sm_ok) return NULL;

        /* Unified collision surface topology (Cloth + Soft Body boundary faces/edges) */
        if (num_faces > 0 && faces) {
            if (!ocl_upload_static(&ms->d_faces, &ms->cap_faces, faces, (size_t)num_faces * 3 * sizeof(int32_t))) return NULL;
        }
        if (num_edges > 0 && edges) {
            if (!ocl_upload_static(&ms->d_edges, &ms->cap_edges, edges, (size_t)num_edges * 2 * sizeof(int32_t))) return NULL;
        }
        if (num_vt_filter > 0 && vt_filter) {
            if (!zhilan_upload_filter(&ms->d_vt_filter, &ms->cap_vt_filter, vt_filter, num_vt_filter, N, num_faces)) return NULL;
        }
        if (num_ee_filter > 0 && ee_filter) {
            if (!zhilan_upload_filter(&ms->d_ee_filter, &ms->cap_ee_filter, ee_filter, num_ee_filter, num_edges, num_edges)) return NULL;
        }

        /* Cloth elasticity topology */
        if (num_cloth_faces > 0 && dm_inv && area) {
            if (!ocl_upload_static(&ms->d_dm_inv, &ms->cap_dm_inv, dm_inv, (size_t)num_cloth_faces * 4 * sizeof(float))) return NULL;
            if (!ocl_upload_static(&ms->d_area,   &ms->cap_area,   area,   (size_t)num_cloth_faces * sizeof(float)))     return NULL;
            if (has_fm) {
                if (!ocl_upload_static(&ms->d_cloth_mat, &ms->cap_cloth_mat, cloth_face_mat, (size_t)num_cloth_faces * 3 * sizeof(float))) return NULL;
            }
        }
        if (num_hinges > 0 && hinges && bending_weight) {
            if (!ocl_upload_static(&ms->d_hinges, &ms->cap_hinges, hinges,         (size_t)num_hinges * 4 * sizeof(int32_t))) return NULL;
            if (!ocl_upload_static(&ms->d_bend_w, &ms->cap_bend_w, bending_weight, (size_t)num_hinges * sizeof(float)))       return NULL;
        }
        if (num_stitches > 0 && stitch_indices && stitch_ratios) {
            int32_t *mate = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            if (!mate) return NULL;
            for (int i = 0; i < N; ++i) mate[i] = -1;
            for (int j = 0; j < num_stitches; ++j) {
                int a = stitch_indices[3*j], b = stitch_indices[3*j+1], c = stitch_indices[3*j+2];
                if (a < 0 || a >= N || b < 0 || b >= N || c < 0 || c >= N) {
                    free(mate); return NULL;
                }
                if (b != c || a == b) {
                    mate[a] = mate[b] = mate[c] = -2;
                    continue;
                }
                mate[a] = mate[a] == -1 ? b : -2;
                mate[b] = mate[b] == -1 ? a : -2;
            }
            /* A mate is eligible only when both endpoints are unique. */
            for (int i = 0; i < N; ++i)
                if (mate[i] >= 0 && mate[mate[i]] != i) mate[i] = -2;
            int ok = ocl_upload_ro(&ms->d_seam_mate, &ms->cap_seam_mate, mate, (size_t)N*sizeof(int32_t), CL_TRUE);
            free(mate);
            if (!ok) return NULL;
            if (!ocl_upload_static(&ms->d_st_idx, &ms->cap_st_idx, stitch_indices, (size_t)num_stitches * 3 * sizeof(int32_t))) return NULL;
            if (!ocl_upload_static(&ms->d_st_rat, &ms->cap_st_rat, stitch_ratios,  (size_t)num_stitches * sizeof(float)))       return NULL;
        }

        /* Volumetric tetrahedral topology (with optional per-tet Lame parameters for heterogeneous soft bodies!) */
        if (num_tets > 0 && tets && tet_dm_inv && tet_volume) {
            if (!ocl_upload_static(&ms->d_tets,    &ms->cap_tets,    tets,       (size_t)num_tets * 4 * sizeof(int32_t))) return NULL;
            if (!ocl_upload_static(&ms->d_tet_dm,  &ms->cap_tet_dm,  tet_dm_inv, (size_t)num_tets * 9 * sizeof(float)))   return NULL;
            if (!ocl_upload_static(&ms->d_tet_vol, &ms->cap_tet_vol, tet_volume, (size_t)num_tets * sizeof(float)))       return NULL;
            if (has_tl) {
                if (!ocl_upload_static(&ms->d_tet_lame, &ms->cap_tet_lame, tet_lame, (size_t)num_tets * 2 * sizeof(float))) return NULL;
            }
        }

        ms->mesh_id = mesh_id; ms->geom_version = geom_version;
        ms->N = N; ms->num_cloth_verts = num_cloth_verts; ms->num_cloth_faces = num_cloth_faces;
        ms->num_neighbors = num_neighbors;
        ms->num_faces = num_faces; ms->num_edges = num_edges; ms->num_hinges = num_hinges;
        ms->num_stitches = num_stitches; ms->num_tets = num_tets;
        ms->num_vt_filter = num_vt_filter; ms->num_ee_filter = num_ee_filter;
        ms->has_face_mat = has_fm; ms->has_tet_lame = has_tl;
    }
    size_t s3 = (size_t)N * 3 * sizeof(float);
    if (!ocl_ensure_buf(&ms->d_pos,       &ms->cap_pos,       s3, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_vel,       &ms->cap_vel,       s3, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_prev_vel,  &ms->cap_prev_vel,  s3, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_last_grad, &ms->cap_last_grad, s3, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_last_upd,  &ms->cap_last_upd,  s3, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_ls_a,      &ms->cap_ls_a,      64, CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&ms->d_ls_b,      &ms->cap_ls_b,      64, CL_MEM_READ_WRITE)) {
        ms->state_version = 0;
        ms->state_vram_only = 0;
        return NULL;
    }
    return ms;
}

/* =========================================================================
 * Exported GPU API
 * ========================================================================= */
NEDO_EXPORT int nedo_gpu_available(void) { return nedo_ocl_init(); }

NEDO_EXPORT const char *nedo_gpu_info(void) {
    if (nedo_ocl_init()) return g_ocl.info_str;
    return g_ocl.last_error[0] ? g_ocl.last_error : "No GPU";
}

#define NEDO_OCL_BVH_MAX_REFITS 64

static void ocl_col_invalidate(NedoOclColliderBVH *col) {
    col->active = 0;
    col->sig = 0;
    col->is_static = 0;
    col->num_verts = 0;
    col->num_tris = 0;
    col->num_nodes = 0;
    col->num_leaves = 0;
    col->refit_count = 0;
    col->gpu_refit_pass = 0;
    col->has_valid_curr_vram = 0;
    col->sdf_active = 0;
}

static void ocl_col_bake_sdf(NedoOclColliderBVH *col) {
    col->sdf_active = 0;
    if (!col || !col->is_static || col->num_tris < 8 || col->num_nodes <= 0 ||
        !g_ocl.k_bake_static_sdf || !col->d_node_skip || !col->host_bvh.node_lo || !col->host_bvh.node_hi) {
        return;
    }
    float lo[3] = { col->host_bvh.node_lo[0], col->host_bvh.node_lo[1], col->host_bvh.node_lo[2] };
    float hi[3] = { col->host_bvh.node_hi[0], col->host_bvh.node_hi[1], col->host_bvh.node_hi[2] };
    float pad = 0.10f;
    float sx = (hi[0] - lo[0]) + 2.0f * pad;
    float sy = (hi[1] - lo[1]) + 2.0f * pad;
    float sz = (hi[2] - lo[2]) + 2.0f * pad;
    float max_span = sx > sy ? sx : sy;
    if (sz > max_span) max_span = sz;
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz) || max_span <= 1e-4f || max_span > 200.0f) return;

    float vol = sx * sy * sz;
    float h = cbrtf(vol / 200000.0f);
    if (h < 0.008f) h = 0.008f;
    int nx = (int)ceilf(sx / h);
    int ny = (int)ceilf(sy / h);
    int nz = (int)ceilf(sz / h);
    if (nx < 4) nx = 4; else if (nx > 192) nx = 192;
    if (ny < 4) ny = 4; else if (ny > 192) ny = 192;
    if (nz < 4) nz = 4; else if (nz > 192) nz = 192;
    float hx = sx / (float)nx, hy = sy / (float)ny, hz = sz / (float)nz;
    h = hx > hy ? hx : hy;
    if (hz > h) h = hz;
    /* Keep total voxels capped around ~240K (~3.8MB) so SDF stays L2-cache resident. */
    while ((size_t)nx * (size_t)ny * (size_t)nz > 240000u) {
        h *= 1.08f;
        nx = (int)ceilf(sx / h); if (nx < 4) nx = 4;
        ny = (int)ceilf(sy / h); if (ny < 4) ny = 4;
        nz = (int)ceilf(sz / h); if (nz < 4) nz = 4;
    }
    float sdf_lo[3] = {
        0.5f * (lo[0] + hi[0] - (float)nx * h),
        0.5f * (lo[1] + hi[1] - (float)ny * h),
        0.5f * (lo[2] + hi[2] - (float)nz * h)
    };
    size_t tot = (size_t)nx * (size_t)ny * (size_t)nz;
    size_t bytes = tot * 4 * sizeof(float);
    if (!ocl_ensure_buf(&col->d_sdf_buf, &col->cap_sdf_buf, bytes, CL_MEM_READ_WRITE)) return;

    float bake_max_r = 0.14f;
    if (2.5f * h > bake_max_r) bake_max_r = 2.5f * h;
    float crease_margin = 2.2f * h;
    if (crease_margin < 0.032f) crease_margin = 0.032f;
    float sdf_lo_h[4] = { sdf_lo[0], sdf_lo[1], sdf_lo[2], h };

    cl_kernel k = g_ocl.k_bake_static_sdf;
    cl_int err = CL_SUCCESS;
    err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),       &nx);
    err |= g_ocl.clSetKernelArg(k, 1,  sizeof(int),       &ny);
    err |= g_ocl.clSetKernelArg(k, 2,  sizeof(int),       &nz);
    err |= g_ocl.clSetKernelArg(k, 3,  sizeof(float) * 4, sdf_lo_h);
    err |= g_ocl.clSetKernelArg(k, 4,  sizeof(float),     &bake_max_r);
    err |= g_ocl.clSetKernelArg(k, 5,  sizeof(float),     &crease_margin);
    err |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem),    &col->d_curr_verts);
    err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem),    &col->d_tris);
    err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem),    &col->d_node_lo);
    err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem),    &col->d_node_hi);
    err |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem),    &col->d_node_lr);
    err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem),    &col->d_node_skip);
    err |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem),    &col->d_tri_order);
    err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem),    &col->d_sdf_buf);
    size_t lsz = 128, gsz = ocl_round_up(tot, lsz);
    err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    if (err != CL_SUCCESS) return;

    if (g_ocl.use_img3d) {
        if (!col->d_sdf_img || col->sdf_img_w != nx || col->sdf_img_h != ny || col->sdf_img_d != nz) {
            if (col->d_sdf_img) {
                g_ocl.clFinish(g_ocl.queue);
                g_ocl.clReleaseMemObject(col->d_sdf_img);
                col->d_sdf_img = NULL;
                col->sdf_img_w = col->sdf_img_h = col->sdf_img_d = 0;
            }
            cl_image_format fmt = { CL_RGBA, CL_FLOAT };
            cl_image_desc desc;
            memset(&desc, 0, sizeof(desc));
            desc.image_type = CL_MEM_OBJECT_IMAGE3D;
            desc.image_width = (size_t)nx;
            desc.image_height = (size_t)ny;
            desc.image_depth = (size_t)nz;
            cl_int ierr = CL_SUCCESS;
            col->d_sdf_img = g_ocl.clCreateImage(g_ocl.ctx, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &ierr);
            if (ierr != CL_SUCCESS || !col->d_sdf_img) {
                col->d_sdf_img = NULL;
                return;
            }
            col->sdf_img_w = nx; col->sdf_img_h = ny; col->sdf_img_d = nz;
        }
        size_t origin[3] = { 0, 0, 0 };
        size_t region[3] = { (size_t)nx, (size_t)ny, (size_t)nz };
        if (g_ocl.clEnqueueCopyBufferToImage(g_ocl.queue, col->d_sdf_buf, col->d_sdf_img, 0, origin, region, 0, NULL, NULL) != CL_SUCCESS) {
            return;
        }
    }
    col->sdf_nx = nx; col->sdf_ny = ny; col->sdf_nz = nz;
    col->sdf_lo[0] = sdf_lo[0]; col->sdf_lo[1] = sdf_lo[1]; col->sdf_lo[2] = sdf_lo[2];
    col->sdf_h = h;
    col->sdf_pad = 1.0f * h;
    col->sdf_active = 1;
}

static int ocl_verts_finite(const float *v, int num_verts) {
    size_t n3 = (size_t)num_verts * 3;
    for (size_t i = 0; i < n3; ++i) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

static void ocl_col_sync_in_flight(NedoOclColliderBVH *col) {
    if (col->bvh_in_flight) {
        g_ocl.clFinish(g_ocl.queue);
        col->bvh_in_flight = 0;
    }
}

static int ocl_col_ensure_host_buf(void **ptr, size_t *cap, size_t bytes) {
    if (bytes == 0) return 1;
    if (*ptr && *cap >= bytes) return 1;
    void *next = malloc(bytes);
    if (!next) return 0;
    free(*ptr);
    *ptr = next;
    *cap = bytes;
    return 1;
}

static int ocl_col_stage_verts(
    NedoOclColliderBVH *col,
    const float *prev_verts,
    const float *curr_verts,
    size_t vert_bytes,
    int use_prev
) {
    if (!ocl_col_ensure_host_buf((void **)&col->host_curr_verts, &col->cap_host_curr_verts, vert_bytes)) {
        return 0;
    }
    memcpy(col->host_curr_verts, curr_verts, vert_bytes);
    if (use_prev) {
        if (!ocl_col_ensure_host_buf((void **)&col->host_prev_verts, &col->cap_host_prev_verts, vert_bytes)) {
            return 0;
        }
        memcpy(col->host_prev_verts, prev_verts, vert_bytes);
    }
    return 1;
}

static int ocl_set_collider_slot(
    NedoOclColliderBVH *col,
    uint64_t collider_sig, int is_static,
    int num_verts, const float *prev_verts, const float *curr_verts,
    int num_tris, const int32_t *tris
) {
    if (!nedo_ocl_init()) return -1;
    if (num_tris <= 0 || num_verts <= 0 || !curr_verts || !tris) {
        ocl_col_invalidate(col);
        return 0;
    }
    if (is_static && col->active && col->is_static && col->sig == collider_sig &&
        col->num_verts == num_verts && col->num_tris == num_tris) {
        col->stat_static_hit++;
        return 0; /* 100% static VRAM BVH + SDF cache hit */
    }

    const int static_flag = is_static ? 1 : 0;
    const int use_prev = (!static_flag && prev_verts != NULL && prev_verts != curr_verts);
    const size_t vert_bytes = (size_t)num_verts * 3 * sizeof(float);
    const size_t tri_bytes  = (size_t)num_tris * 3 * sizeof(int32_t);

    /* Topology reuse check: allow identical triangles or small local retriangulations
     * (e.g. a few bent quad diagonals) to refit in place; extensive changes still rebuild. */
    int can_refit = 0;
    int tris_changed = 0;
    if (col->active &&
        col->host_bvh.num_nodes > 0 &&
        col->host_bvh.num_tris == num_tris &&
        col->num_verts == num_verts &&
        col->num_tris == num_tris &&
        col->host_tris != NULL &&
        col->d_tris != NULL &&
        col->d_node_lr != NULL &&
        col->d_tri_order != NULL &&
        col->refit_count < NEDO_OCL_BVH_MAX_REFITS) {
        if (memcmp(col->host_tris, tris, tri_bytes) == 0) {
            can_refit = 1;
        } else {
            int changed_tris = 0;
            const int max_local_changes = num_tris / 16;
            for (int f = 0; f < num_tris; ++f) {
                const int32_t *nt = tris + (size_t)f * 3;
                const int32_t *ot = col->host_tris + (size_t)f * 3;
                if (nt[0] != ot[0] || nt[1] != ot[1] || nt[2] != ot[2]) {
                    if ((unsigned)nt[0] >= (unsigned)num_verts ||
                        (unsigned)nt[1] >= (unsigned)num_verts ||
                        (unsigned)nt[2] >= (unsigned)num_verts) {
                        ocl_col_invalidate(col);
                        return -1;
                    }
                    changed_tris++;
                    if (changed_tris > max_local_changes) {
                        break;
                    }
                }
            }
            if (changed_tris <= max_local_changes) {
                can_refit = 1;
                tris_changed = 1;
            }
        }
    }

    if (can_refit) {
        ocl_col_sync_in_flight(col);
        col->sdf_active = 0;

        const int can_gpu_refit = (
            g_ocl.k_bvh_refit != NULL &&
            col->d_parent != NULL &&
            col->d_leaf_nodes != NULL &&
            col->d_visit != NULL &&
            col->d_node_lo != NULL &&
            col->d_node_hi != NULL &&
            col->num_leaves > 0
        );

        if (can_gpu_refit) {
            if (!ocl_verts_finite(curr_verts, num_verts)) {
                ocl_col_invalidate(col);
                return -1;
            }
            int swapped_prev = 0;
            if (use_prev && col->has_valid_curr_vram && col->host_curr_verts != NULL &&
                col->d_curr_verts != NULL &&
                memcmp(col->host_curr_verts, prev_verts, vert_bytes) == 0) {
                cl_mem tmp_m = col->d_prev_verts; col->d_prev_verts = col->d_curr_verts; col->d_curr_verts = tmp_m;
                size_t tmp_c = col->cap_prev_verts; col->cap_prev_verts = col->cap_curr_verts; col->cap_curr_verts = tmp_c;
                float *tmp_h = col->host_prev_verts; col->host_prev_verts = col->host_curr_verts; col->host_curr_verts = tmp_h;
                size_t tmp_hc = col->cap_host_prev_verts; col->cap_host_prev_verts = col->cap_host_curr_verts; col->cap_host_curr_verts = tmp_hc;
                if (!ocl_col_ensure_host_buf((void **)&col->host_curr_verts, &col->cap_host_curr_verts, vert_bytes)) {
                    ocl_col_invalidate(col);
                    return -1;
                }
                memcpy(col->host_curr_verts, curr_verts, vert_bytes);
                swapped_prev = 1;
            } else {
                if (use_prev && !ocl_verts_finite(prev_verts, num_verts)) {
                    ocl_col_invalidate(col);
                    return -1;
                }
                if (!ocl_col_stage_verts(col, prev_verts, curr_verts, vert_bytes, use_prev)) {
                    ocl_col_invalidate(col);
                    return -1;
                }
            }
            if (tris_changed) {
                memcpy(col->host_tris, tris, tri_bytes);
            }

            const float *src_curr = col->host_curr_verts;
            const float *src_prev = use_prev ? col->host_prev_verts : src_curr;
            int ok = 1;
            ok &= ocl_upload_static(&col->d_curr_verts, &col->cap_curr_verts, src_curr, vert_bytes);
            if (!swapped_prev) {
                ok &= ocl_upload_static(&col->d_prev_verts, &col->cap_prev_verts, src_prev, vert_bytes);
            }
            if (tris_changed) {
                ok &= ocl_upload_static(&col->d_tris, &col->cap_tris, col->host_tris, tri_bytes);
            }
            if (ok) {
                int pass_id = ++col->gpu_refit_pass;
                cl_kernel k = g_ocl.k_bvh_refit;
                cl_mem pv_mem = use_prev ? col->d_prev_verts : col->d_curr_verts;
                cl_int kerr = CL_SUCCESS;
                kerr |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &col->num_leaves);
                kerr |= g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &col->d_leaf_nodes);
                kerr |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &col->d_parent);
                kerr |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &col->d_node_lr);
                kerr |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &col->d_tri_order);
                kerr |= g_ocl.clSetKernelArg(k, 5,  sizeof(cl_mem), &col->d_tris);
                kerr |= g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &pv_mem);
                kerr |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &col->d_curr_verts);
                kerr |= g_ocl.clSetKernelArg(k, 8,  sizeof(int),    &use_prev);
                kerr |= g_ocl.clSetKernelArg(k, 9,  sizeof(int),    &pass_id);
                kerr |= g_ocl.clSetKernelArg(k, 10, sizeof(cl_mem), &col->d_visit);
                kerr |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &col->d_node_lo);
                kerr |= g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &col->d_node_hi);
                size_t lsz = 128, gsz = ocl_round_up((size_t)col->num_leaves, lsz);
                kerr |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
                if (kerr != CL_SUCCESS) ok = 0;
            }
            col->bvh_in_flight = 1;
            if (!ok) {
                ocl_col_sync_in_flight(col);
                ocl_col_invalidate(col);
                return -1;
            }
            col->active = 1;
            col->sig = collider_sig;
            col->is_static = static_flag;
            col->has_valid_curr_vram = 1;
            col->refit_count++;
            col->stat_refit++;
            return 0;
        }

        if (!ocl_col_stage_verts(col, prev_verts, curr_verts, vert_bytes, use_prev)) {
            ocl_col_invalidate(col);
            return -1;
        }
        if (tris_changed) {
            memcpy(col->host_tris, tris, tri_bytes);
        }

        const float *src_curr = col->host_curr_verts;
        const float *src_prev = use_prev ? col->host_prev_verts : src_curr;
        if (!nedo_bvh_refit(
                &col->host_bvh,
                use_prev ? src_prev : NULL,
                src_curr,
                num_verts,
                col->host_tris,
                num_tris)) {
            ocl_col_invalidate(col);
            return -1;
        }

        int ok = 1;
        int bvh_num_nodes = col->host_bvh.num_nodes;
        ok &= ocl_upload_static(&col->d_curr_verts, &col->cap_curr_verts, src_curr, vert_bytes);
        ok &= ocl_upload_static(&col->d_prev_verts, &col->cap_prev_verts, src_prev, vert_bytes);
        if (tris_changed) {
            ok &= ocl_upload_static(&col->d_tris, &col->cap_tris, col->host_tris, tri_bytes);
        }
        ok &= ocl_upload_rw_async(&col->d_node_lo,    &col->cap_node_lo,    col->host_bvh.node_lo, (size_t)bvh_num_nodes * 4 * sizeof(float));
        ok &= ocl_upload_rw_async(&col->d_node_hi,    &col->cap_node_hi,    col->host_bvh.node_hi, (size_t)bvh_num_nodes * 4 * sizeof(float));
        col->bvh_in_flight = 1;

        if (!ok) {
            ocl_col_sync_in_flight(col);
            ocl_col_invalidate(col);
            return -1;
        }
        col->active = 1;
        col->sig = collider_sig;
        col->is_static = static_flag;
        col->num_nodes = bvh_num_nodes;
        col->has_valid_curr_vram = 1;
        col->refit_count++;
        col->stat_refit++;
        return 0;
    }

    /* Full rebuild into temporary BVH before touching/freeing any cached host buffers. */
    NedoFlatBVH bvh = {0};
    if (!nedo_bvh_build(curr_verts, num_verts, tris, num_tris, &bvh)) {
        ocl_col_invalidate(col);
        return -1;
    }
    if (use_prev) {
        if (!nedo_bvh_refit(&bvh, prev_verts, curr_verts, num_verts, tris, num_tris)) {
            nedo_bvh_free(&bvh);
            ocl_col_invalidate(col);
            return -1;
        }
    }

    /* Wait only if prior async uploads are still reading cached host buffers. */
    ocl_col_sync_in_flight(col);

    if (!ocl_col_stage_verts(col, prev_verts, curr_verts, vert_bytes, use_prev) ||
        !ocl_col_ensure_host_buf((void **)&col->host_tris, &col->cap_host_tris, tri_bytes)) {
        nedo_bvh_free(&bvh);
        ocl_col_invalidate(col);
        return -1;
    }
    memcpy(col->host_tris, tris, tri_bytes);
    nedo_bvh_free(&col->host_bvh);
    col->host_bvh = bvh;

    const float *src_curr = col->host_curr_verts;
    const float *src_prev = use_prev ? col->host_prev_verts : src_curr;
    int ok = 1;
    int bvh_num_nodes = col->host_bvh.num_nodes;
    ok &= ocl_upload_static(&col->d_curr_verts, &col->cap_curr_verts, src_curr, vert_bytes);
    ok &= ocl_upload_static(&col->d_prev_verts, &col->cap_prev_verts, src_prev, vert_bytes);
    ok &= ocl_upload_static(&col->d_tris,       &col->cap_tris,       col->host_tris, tri_bytes);
    ok &= ocl_upload_rw_async(&col->d_node_lo,    &col->cap_node_lo,    col->host_bvh.node_lo, (size_t)bvh_num_nodes * 4 * sizeof(float));
    ok &= ocl_upload_rw_async(&col->d_node_hi,    &col->cap_node_hi,    col->host_bvh.node_hi, (size_t)bvh_num_nodes * 4 * sizeof(float));
    ok &= ocl_upload_static(&col->d_node_lr,    &col->cap_node_lr,    col->host_bvh.node_lr, (size_t)bvh_num_nodes * 2 * sizeof(int32_t));
    ok &= ocl_upload_static(&col->d_tri_order,  &col->cap_tri_order,  col->host_bvh.tri_order, (size_t)num_tris * sizeof(int32_t));
    if (ok && g_ocl.k_body_bvh_query != NULL && col->host_bvh.node_skip != NULL) {
        ok &= ocl_upload_static(&col->d_node_skip, &col->cap_node_skip, col->host_bvh.node_skip, (size_t)bvh_num_nodes * sizeof(int32_t));
    }
    int num_leaves = 0;
    if (ok && g_ocl.k_bvh_refit != NULL) {
        size_t nb = (size_t)bvh_num_nodes * sizeof(int32_t);
        if (ocl_col_ensure_host_buf((void **)&col->host_parent, &col->cap_host_parent, nb) &&
            ocl_col_ensure_host_buf((void **)&col->host_leaves, &col->cap_host_leaves, nb)) {
            int32_t *par = col->host_parent;
            int32_t *lvs = col->host_leaves;
            for (int i = 0; i < bvh_num_nodes; ++i) par[i] = -1;
            for (int i = 0; i < bvh_num_nodes; ++i) {
                int l = col->host_bvh.node_lr[(size_t)i * 2 + 0];
                int r = col->host_bvh.node_lr[(size_t)i * 2 + 1];
                if (l >= 0) {
                    par[l] = i;
                    par[r] = i;
                } else {
                    lvs[num_leaves++] = i;
                }
            }
            int32_t *zeros = (int32_t *)calloc((size_t)bvh_num_nodes, sizeof(int32_t));
            if (zeros) {
                ok &= ocl_upload_static(&col->d_parent, &col->cap_parent, par, nb);
                ok &= ocl_upload_static(&col->d_leaf_nodes, &col->cap_leaf_nodes, lvs, (size_t)num_leaves * sizeof(int32_t));
                ok &= ocl_ensure_buf(&col->d_visit, &col->cap_visit, nb, CL_MEM_READ_WRITE);
                if (ok) {
                    ok &= (g_ocl.clEnqueueWriteBuffer(g_ocl.queue, col->d_visit, CL_TRUE, 0, nb, zeros, 0, NULL, NULL) == CL_SUCCESS);
                }
                free(zeros);
            } else {
                num_leaves = 0;
            }
        }
    }
    /* Keep host staging buffers alive until the next frame sync so we avoid a mid-frame clFinish stall. */
    col->bvh_in_flight = 1;

    if (!ok) {
        ocl_col_sync_in_flight(col);
        nedo_bvh_free(&col->host_bvh);
        ocl_col_invalidate(col);
        return -1;
    }
    col->active = 1;
    col->sig = collider_sig;
    col->is_static = static_flag;
    col->num_verts = num_verts;
    col->num_tris = num_tris;
    col->num_nodes = bvh_num_nodes;
    col->num_leaves = num_leaves;
    col->gpu_refit_pass = 0;
    col->has_valid_curr_vram = 1;
    col->refit_count = 0;
    col->stat_rebuild++;
    if (static_flag) {
        ocl_col_bake_sdf(col);
    } else {
        col->sdf_active = 0;
    }
    return 0;
}

NEDO_EXPORT int nedo_gpu_set_colliders(
    uint64_t collider_sig, int is_static,
    int num_verts, const float *prev_verts, const float *curr_verts,
    int num_tris, const int32_t *tris
) {
    ocl_col_invalidate(&g_ocl_col_static);
    return ocl_set_collider_slot(&g_ocl_col, collider_sig, is_static, num_verts, prev_verts, curr_verts, num_tris, tris);
}

NEDO_EXPORT int nedo_gpu_set_collider_layers(
    uint64_t static_sig, int s_nv, const float *s_verts, int s_nt, const int32_t *s_tris,
    uint64_t dyn_sig, int d_nv, const float *d_prev, const float *d_curr, int d_nt, const int32_t *d_tris
) {
    int rc_s = ocl_set_collider_slot(&g_ocl_col_static, static_sig, 1, s_nv, s_verts, s_verts, s_nt, s_tris);
    if (rc_s != 0) return rc_s;
    return ocl_set_collider_slot(&g_ocl_col, dyn_sig, 0, d_nv, d_prev, d_curr, d_nt, d_tris);
}

NEDO_EXPORT void nedo_gpu_collider_stats(uint64_t *out3) {
    if (!out3) return;
    out3[0] = g_ocl_col.stat_rebuild;
    out3[1] = g_ocl_col.stat_refit;
    out3[2] = g_ocl_col.stat_static_hit;
}

NEDO_EXPORT void nedo_gpu_collider_layer_stats(uint64_t *out7) {
    if (!out7) return;
    out7[0] = g_ocl_col_static.stat_rebuild;
    out7[1] = g_ocl_col_static.stat_refit;
    out7[2] = g_ocl_col_static.stat_static_hit;
    out7[3] = g_ocl_col.stat_rebuild;
    out7[4] = g_ocl_col.stat_refit;
    out7[5] = g_ocl_col.stat_static_hit;
    out7[6] = (uint64_t)(g_ocl_col_static.sdf_active || (g_ocl_col.active && g_ocl_col.sdf_active));
}


/* AC9 elastic bands. No extra work for an ordinary Live garment except two uniform arguments. */
/* The CSR graph and the AC9 welded proxy are immutable for the preview lifetime.
 * Precompute limits once when the graph or target lengths change. */
/* Reuse the resident body BVH for the few user-marked rim points. Reuse scratch
 * storage between frames. No host collision query and no readback of BVH data. */
NEDO_EXPORT int zhilan_grip_mask(int n, const float *p, float gap, unsigned char *mask) {
    if (!p || !mask || n <= 0 || gap <= 0.f || !nedo_ocl_init() ||
        (!g_ocl_col_static.active && !g_ocl_col.active)) return -1;
    size_t bytes = (size_t)n*3*sizeof(float);
    if (!g_ocl_work.d_target || g_ocl_work.cap_target < bytes ||
        !g_ocl_work.d_body_pts || g_ocl_work.cap_body_pts < bytes ||
        !g_ocl_work.d_body_disp || !g_ocl_work.d_body_nrm) return -1;
    cl_int err = g_ocl.clEnqueueWriteBuffer(g_ocl.queue,g_ocl_work.d_target,
        CL_TRUE,0,bytes,p,0,NULL,NULL);
    if (err != CL_SUCCESS) return -1;
    err = ocl_enqueue_body_query_gpu(n,g_ocl_work.d_target,1.f,1.f,gap+.00045f,gap,n,2,
        g_ocl_work.d_body_pts,g_ocl_work.d_body_disp,g_ocl_work.d_body_nrm);
    if (err != CL_SUCCESS) return -1;
    return g_ocl.clEnqueueReadBuffer(g_ocl.queue,g_ocl_work.d_body_pts,
        CL_TRUE,0,(size_t)n,mask,0,NULL,NULL)==CL_SUCCESS ? 0 : -1;
}

/* Blender transport: expand the seam index table, restore Z up and validate
 * bounds as a single copy. Each caller keeps its own independent frame. */
NEDO_EXPORT int zhilan_copy_frame(int n, int m, const int32_t *map,
                                 const float *src, float *dst, float bound) {
    if (n<=0 || m<=0 || !map || !src || !dst || !(bound > 0.f)) return -1;
    uint32_t max_bits;
    memcpy(&max_bits,&bound,sizeof(uint32_t));
    for (int i=0; i<n; ++i) {
        int j = map[i];
        if ((unsigned)j >= (unsigned)m) return -1;
        const float *p = src + 3*(size_t)j;
        uint32_t bits[3];
        memcpy(bits,p,sizeof(bits));
        /* Detect non-finite coordinates even if compiled with /fp:fast. */
        if ((bits[0]&0x7fffffffU) > max_bits || (bits[1]&0x7fffffffU) > max_bits ||
            (bits[2]&0x7fffffffU) > max_bits) return -1;
        dst[0] = p[0]; dst[1] = -p[2]; dst[2] = p[1]; dst += 3;
    }
    return 0;
}

NEDO_EXPORT int ac9_nedo_limits(uint64_t id, int n, int num, const float *rest, const float *grow,
                               const int32_t *src, const int32_t *dst) {
    g_ocl_work.limit_mesh_id=0;
    if(!id || n<=0 || num<=0 || !rest || !src || !dst || !nedo_ocl_init()) return -1;
    size_t sz=(size_t)num*sizeof(float);
    if(!ocl_ensure_buf(&g_ocl_work.d_limit,&g_ocl_work.cap_limit,sz,CL_MEM_READ_WRITE)) return -1;
    float *a=(float*)malloc(sz);
    if(!a) return -1;
    for(int r=0;r<num;r++){
        int i=src[r], j=dst[r];
        if((unsigned)i>=(unsigned)n || (unsigned)j>=(unsigned)n){free(a); return -1;}
        const float *x=rest+3*(size_t)i, *y=rest+3*(size_t)j;
        float dx=x[0]-y[0],dy=x[1]-y[1],dz=x[2]-y[2];
        float s=grow?fmaxf(1.f,fmaxf(grow[i],grow[j])):1.f;
        a[r]=fmaxf(.001f,1.33f*s*sqrtf(dx*dx+dy*dy+dz*dz)+.0003f);
    }
    cl_int rc=g_ocl.clEnqueueWriteBuffer(g_ocl.queue,g_ocl_work.d_limit,CL_TRUE,0,sz,a,0,NULL,NULL);
    free(a);
    if(rc!=CL_SUCCESS) return -1;
    g_ocl_work.limit_mesh_id=id; g_ocl_work.limit_n=n; g_ocl_work.limit_num=num;
    return 0;
}

/* The Live worker owns one active garment. Each hinge stores yield angle
   and the unloaded angle of a bounded spring-slider friction element. */
NEDO_EXPORT int zhilan_bend_memory(uint64_t id, int count, float ratio, float *data, int read) {
    if (!id || count <= 0 || !data || !nedo_ocl_init()) return -1;
    size_t bytes = 2 * (size_t)count * sizeof(float);
    if (read) {
        if (id != g_ocl_work.bend_mesh_id || count != g_ocl_work.bend_count) return -1;
        return g_ocl.clEnqueueReadBuffer(g_ocl.queue,g_ocl_work.d_bend_memory,CL_TRUE,0,bytes,data,0,NULL,NULL);
    }
    g_ocl_work.bend_mesh_id = 0;
    if (!ocl_ensure_buf(&g_ocl_work.d_bend_memory,&g_ocl_work.cap_bend_memory,bytes,CL_MEM_READ_WRITE) ||
        !ocl_ensure_buf(&g_ocl_work.d_bend_backup,&g_ocl_work.cap_bend_backup,bytes,CL_MEM_READ_WRITE)) return -1;
    if (g_ocl.clEnqueueWriteBuffer(g_ocl.queue,g_ocl_work.d_bend_memory,CL_TRUE,0,bytes,data,0,NULL,NULL)) return -1;
    g_ocl_work.bend_ratio = ratio;
    g_ocl_work.bend_count = count;
    g_ocl_work.bend_mesh_id = id;
    return 0;
}

/* Seam edits are rare. Keep the normal preview free of velocity readbacks. */
NEDO_EXPORT int zhilan_read_motion(uint64_t mesh_id, int n, float *vel, float *prev) {
    if (!mesh_id || n <= 0 || !vel || !prev) return -1;
    for (int i = -1; i < g_ocl_mesh_cap; ++i) {
        NedoOclMeshSlot *ms = i < 0 ? &g_ocl_scratch_mesh : &g_ocl_meshes[i];
        if (ms->mesh_id != mesh_id || ms->N != n) continue;
        size_t bytes = (size_t)n * 3 * sizeof(float);
        if (g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_vel, CL_TRUE, 0, bytes, vel, 0, NULL, NULL)) return -1;
        return g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_prev_vel, CL_TRUE, 0, bytes, prev, 0, NULL, NULL);
    }
    return -1;
}

NEDO_EXPORT int ac9_nedo_grip(uint64_t mesh_id, int n, const float *mu, float kinetic) {
    g_ocl_work.cuff_dynamic = kinetic;
    g_ocl_work.cuff_mesh_id = 0;
    g_ocl_work.cuff_n = 0;
    if (!mesh_id || n <= 0 || !mu) return 0;
    if (!nedo_ocl_init()) return -1;
    size_t sz = (size_t)n * sizeof(float);
    if (!ocl_ensure_buf(&g_ocl_work.d_cuff_mu, &g_ocl_work.cap_cuff_mu, 4*sz, CL_MEM_READ_WRITE)) return -1;
    float *init = (float*)calloc(4,sz);
    if(!init) return -1;
    memcpy(init,mu,sz);
    cl_int rc = g_ocl.clEnqueueWriteBuffer(g_ocl.queue,g_ocl_work.d_cuff_mu,CL_TRUE,0,4*sz,init,0,NULL,NULL);
    free(init);
    if (rc != CL_SUCCESS) return -1;
    g_ocl_work.cuff_mesh_id = mesh_id;
    g_ocl_work.cuff_n = n;
    return 0;
}

/* Update the changed span of the AC9 pattern without uploading the entire mesh each frame. */
NEDO_EXPORT int ac9_nedo_rest(uint64_t mesh_id,int nfaces,int start,int count,const float *inv,const float *area) {
    if(!mesh_id || count<=0 || start<0 || nfaces<count || start>nfaces-count || !inv || !area) return -1;
    NedoOclMeshSlot *ms=NULL;
    for (int i=0;i<g_ocl_mesh_cap;i++) {
        if (g_ocl_meshes[i].mesh_id==mesh_id) {ms=g_ocl_meshes+i; break;}
    }
    if (!ms && g_ocl_scratch_mesh.mesh_id==mesh_id) ms=&g_ocl_scratch_mesh;
    if (!ms || !ms->d_dm_inv || !ms->d_area || ms->num_cloth_faces!=nfaces) return 1;
    size_t sz=(size_t)count*sizeof(float), off=(size_t)start*sizeof(float);
    cl_int rc=g_ocl.clEnqueueWriteBuffer(g_ocl.queue,ms->d_dm_inv,CL_TRUE,4*off,4*sz,inv+4*(size_t)start,0,NULL,NULL);
    rc|=g_ocl.clEnqueueWriteBuffer(g_ocl.queue,ms->d_area,CL_TRUE,off,sz,area+start,0,NULL,NULL);
    return rc==CL_SUCCESS?0:-1;
}

NEDO_EXPORT int nedo_gpu_set_grab(uint64_t mesh_id, int N, const float *grab_tgt_k) {
    if (!grab_tgt_k || N <= 0 || mesh_id == 0) {
        g_ocl_work.grab_active = 0;
        g_ocl_work.grab_mesh_id = 0;
        return 0;
    }
    if (!nedo_ocl_init()) return -1;
    size_t sz = (size_t)N * 4 * sizeof(float);
    if (!ocl_ensure_buf(&g_ocl_work.d_grab_tgt_k, &g_ocl_work.cap_grab_tgt_k, sz, CL_MEM_READ_WRITE)) return -1;
    cl_int err = g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_grab_tgt_k, CL_TRUE, 0, sz, grab_tgt_k, 0, NULL, NULL);
    if (err != CL_SUCCESS) return -1;
    g_ocl_work.grab_mesh_id = mesh_id;
    g_ocl_work.grab_active = 1;
    return 0;
}

NEDO_EXPORT int nedo_gpu_set_tiny_diag(uint64_t mesh_id, int N, const float *diag) {
    if (!diag || N <= 0 || mesh_id == 0) {
        g_ocl_work.tiny_diag_active = 0;
        g_ocl_work.tiny_diag_mesh_id = 0;
        return 0;
    }
    if (!nedo_ocl_init()) return -1;
    size_t sz = (size_t)N * sizeof(float);
    if (!ocl_ensure_buf(&g_ocl_work.d_tiny_diag, &g_ocl_work.cap_tiny_diag, sz, CL_MEM_READ_ONLY)) return -1;
    cl_int err = g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_tiny_diag, CL_TRUE, 0, sz, diag, 0, NULL, NULL);
    if (err != CL_SUCCESS) return -1;
    g_ocl_work.tiny_diag_mesh_id = mesh_id;
    g_ocl_work.tiny_diag_active = 1;
    return 0;
}

NEDO_EXPORT int nedo_gpu_set_no_self_body(uint64_t mesh_id, uint64_t geom_version, int N, const int32_t *no_self_body) {
    if (!no_self_body || N <= 0 || mesh_id == 0) {
        g_ocl_work.no_self_active = 0;
        return 0;
    }
    if (!nedo_ocl_init()) return -1;
    if (g_ocl_work.d_no_self_body != NULL &&
        g_ocl_work.no_self_mesh_id == mesh_id &&
        g_ocl_work.no_self_geom_version == geom_version &&
        g_ocl_work.no_self_n == N) {
        g_ocl_work.no_self_active = 1;
        return 0;
    }
    size_t sz = (size_t)N * sizeof(int32_t);
    if (!ocl_ensure_buf(&g_ocl_work.d_no_self_body, &g_ocl_work.cap_no_self_body, sz, CL_MEM_READ_ONLY)) return -1;
    cl_int err = g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_no_self_body, CL_TRUE, 0, sz, no_self_body, 0, NULL, NULL);
    if (err != CL_SUCCESS) return -1;
    int max_b = 0, has_zero = 0;
    for (int i = 0; i < N; ++i) {
        int b = no_self_body[i];
        if (b == 0) has_zero = 1;
        else if (b > max_b) max_b = b;
    }
    if (N > g_ocl_work.cap_host_no_self) {
        int32_t *nb = (int32_t *)realloc(g_ocl_work.host_no_self_body, (size_t)N * sizeof(int32_t));
        if (!nb) return -1;
        g_ocl_work.host_no_self_body = nb;
        g_ocl_work.cap_host_no_self = N;
    }
    memcpy(g_ocl_work.host_no_self_body, no_self_body, sz);
    g_ocl_work.no_self_mesh_id = mesh_id;
    g_ocl_work.no_self_geom_version = geom_version;
    g_ocl_work.no_self_n = N;
    g_ocl_work.no_self_num_bodies = max_b;
    g_ocl_work.no_self_has_zero = has_zero;
    g_ocl_work.no_self_active = 1;
    g_ocl_work.pair_bp_mesh_id = 0;
    g_ocl_work.pair_bp_valid = 0;
    g_ocl_work.ogc_valid = 0;
    return 0;
}

NEDO_EXPORT int nedo_gpu_network_forward_d1(
    uint64_t mesh_id, uint64_t weights_id,
    int N, int W, int num_neighbors,
    const float *grad_in, const float *last_grad, const float *last_update, const float *log_scale_in,
    const uint8_t *pinned, const int32_t *neighbors, const int32_t *row_ptr,
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2,
    float *raw_grad_out, float *update_out, float *log_scale_out
) {
    if (W > 512 || N <= 0 || num_neighbors < 0 || (num_neighbors > 0 && !neighbors) ||
        !grad_in || !last_grad || !last_update || !log_scale_in || !pinned || !row_ptr ||
        !raw_grad_out || !update_out || !log_scale_out || !nedo_ocl_init()) return -1;
    const float *w_ptrs[24] = {
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    };
    if (!ocl_sync_weights(weights_id, W, w_ptrs)) return ocl_fail_pending();
    if (!ocl_ensure_work(N, W, 0, 0, 0, 0)) return ocl_fail_pending();

    size_t est_bytes = ocl_estimate_mesh_bytes(N, 0, num_neighbors, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    NedoOclMeshSlot *ms = ocl_get_mesh_slot_ex(mesh_id, est_bytes);
    if (!ms) return ocl_fail_pending();
    if (ms->mesh_id != mesh_id || ms->N != N || ms->num_neighbors != num_neighbors) {
        ms->mesh_id = 0; ms->geom_version = 0; ms->state_version = 0; ms->state_vram_only = 0;
        if (!ocl_upload_static(&ms->d_pinned, &ms->cap_pinned, pinned, (size_t)N * sizeof(uint8_t))) return ocl_fail_pending();
        if (!ocl_upload_static(&ms->d_neighbors, &ms->cap_neighbors, neighbors, (size_t)num_neighbors * sizeof(int32_t))) return ocl_fail_pending();
        if (!ocl_upload_static(&ms->d_row_ptr, &ms->cap_row_ptr, row_ptr, (size_t)(N + 1) * sizeof(int32_t))) return ocl_fail_pending();
        ms->mesh_id = mesh_id; ms->N = N; ms->num_neighbors = num_neighbors; ms->geom_version = 0;
    }

    size_t s3 = (size_t)N * 3 * sizeof(float);
    float ls6[6] = {
        log_scale_in[0], log_scale_in[1], log_scale_in[2],
        log_scale_in[0], log_scale_in[1], log_scale_in[2]
    };
    cl_int err = CL_SUCCESS;
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_grad,        CL_FALSE, 0, s3, grad_in, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_last_grad,   CL_FALSE, 0, s3, last_grad, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_last_update, CL_FALSE, 0, s3, last_update, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_log_scale_a, CL_FALSE, 0, 6 * sizeof(float), ls6, 0, NULL, NULL);
    err |= ocl_enqueue_network_d1(N, N, W, ms, g_ocl_work.d_grad, g_ocl_work.d_last_grad, g_ocl_work.d_last_update, g_ocl_work.d_log_scale_a, g_ocl_work.d_log_scale_b);
    {
        cl_kernel k = g_ocl.k_update_only;
        g_ocl.clSetKernelArg(k, 0, sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 1, sizeof(int),    &N);
        g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &g_ocl_work.d_dir_out);
        g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &g_ocl_work.d_scale_exp);
        g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &g_ocl_work.d_update_out);
        size_t lsz = 128, gsz = ocl_round_up((size_t)N, lsz);
        err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
    }
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_raw_grad,    CL_FALSE, 0, s3, raw_grad_out, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_update_out,  CL_FALSE, 0, s3, update_out, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_log_scale_b, CL_TRUE,  0, 3 * sizeof(float), log_scale_out, 0, NULL, NULL);
    if (err != CL_SUCCESS) g_ocl.clFinish(g_ocl.queue);
    return (err == CL_SUCCESS) ? 0 : -1;
}

NEDO_EXPORT int nedo_gpu_solve_substep_d1(
    uint64_t mesh_id, uint64_t geom_version, uint64_t weights_id,
    int is_volumetric, int iterations,
    int N, int W, int num_neighbors,
    float *candidate_io, const float *inertial, const float *current,
    float *last_grad_io, float *last_update_io, float *log_scale_io,
    const float *mass, const uint8_t *pinned, int has_pin_targets, const float *pin_target_full,
    const int32_t *neighbors, const int32_t *row_ptr,
    int num_faces, const int32_t *faces, const float *dm_inv, const float *area,
    int num_hinges, const int32_t *hinges, const float *bending_weight,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    int num_tets, const int32_t *tets, const float *tet_dm_inv, const float *tet_volume,
    float tet_mu, float tet_lam,
    float dt, const float *gravity_vec,
    int num_colliders, const float *body_points, const float *body_disp, const float *body_normals,
    float body_radius, float body_stiffness, float friction, float friction_eps,
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2
) {
    if (W > 512 || N <= 0 || iterations <= 0 || !candidate_io || !inertial || !current ||
        !last_grad_io || !last_update_io || !log_scale_io || !mass || !pinned || !row_ptr ||
        !gravity_vec || !nedo_ocl_init()) return -1;
    const float *w_ptrs[24] = {
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    };
    if (!ocl_sync_weights(weights_id, W, w_ptrs)) return ocl_fail_pending();
    if (!ocl_ensure_work(N, W, num_colliders, 0, num_faces, 0)) return ocl_fail_pending();

    int num_cloth_verts = is_volumetric ? 0 : N;
    int num_cloth_faces = is_volumetric ? 0 : num_faces;
    NedoOclMeshSlot *ms = ocl_sync_mesh_slot(
        mesh_id, geom_version, N, num_cloth_verts, num_cloth_faces, num_neighbors,
        num_faces, 0, num_hinges, 0, num_tets, 0, 0,
        mass, pinned, neighbors, row_ptr,
        faces, NULL, NULL, NULL, dm_inv, area, NULL, hinges, bending_weight, NULL, NULL,
        tets, tet_dm_inv, tet_volume, NULL
    );
    if (!ms) return ocl_fail_pending();

    size_t s3 = (size_t)N * 3 * sizeof(float);
    float ls6[6] = {
        log_scale_io[0], log_scale_io[1], log_scale_io[2],
        log_scale_io[0], log_scale_io[1], log_scale_io[2]
    };
    cl_int err = CL_SUCCESS;
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_candidate,   CL_FALSE, 0, s3, candidate_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_inertial,    CL_FALSE, 0, s3, inertial, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_current,     CL_FALSE, 0, s3, current, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_last_grad,   CL_FALSE, 0, s3, last_grad_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_last_update, CL_FALSE, 0, s3, last_update_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_log_scale_a, CL_FALSE, 0, 6 * sizeof(float), ls6, 0, NULL, NULL);
    if (has_pin_targets && pin_target_full) {
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_pin_prev, CL_FALSE, 0, s3, pin_target_full, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_pin_curr, CL_FALSE, 0, s3, pin_target_full, 0, NULL, NULL);
    }
    int active_col = (num_colliders > 0 && body_points && body_disp && body_normals && body_stiffness > 0.0f) ? num_colliders : 0;
    if (active_col > 0) {
        size_t sb = (size_t)N * (size_t)active_col * 3 * sizeof(float);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_body_pts,  CL_FALSE, 0, sb, body_points, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_body_disp, CL_FALSE, 0, sb, body_disp, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_body_nrm,  CL_FALSE, 0, sb, body_normals, 0, NULL, NULL);
    }

    cl_mem ls_in = g_ocl_work.d_log_scale_a, ls_out = g_ocl_work.d_log_scale_b;
    err |= ocl_enqueue_iterations(
        ms, iterations, N, num_cloth_verts, W, num_cloth_faces, num_hinges, num_tets, 0,
        cloth_mu, cloth_bulk, cloth_slope, 0.0f, tet_mu, tet_lam,
        dt, gravity_vec, NULL, 0.0f, active_col, body_radius, body_stiffness, friction, friction_eps,
        0, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.85f, 1e-5f, 0, 0, 0,
        has_pin_targets, 1.0f, g_ocl_work.d_current, g_ocl_work.d_last_grad, g_ocl_work.d_last_update,
        &ls_in, &ls_out
    );

    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_candidate,   CL_FALSE, 0, s3, candidate_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_last_grad,   CL_FALSE, 0, s3, last_grad_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_last_update, CL_FALSE, 0, s3, last_update_io, 0, NULL, NULL);
    err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ls_in,                    CL_TRUE,  0, 6 * sizeof(float), ls6, 0, NULL, NULL);
    if (err != CL_SUCCESS) g_ocl.clFinish(g_ocl.queue);
    int ls_off = is_volumetric ? 3 : 0;
    log_scale_io[0] = ls6[ls_off + 0]; log_scale_io[1] = ls6[ls_off + 1]; log_scale_io[2] = ls6[ls_off + 2];
    return (err == CL_SUCCESS) ? 0 : -1;
}

/* Industrial V4 Unified Multi-Physics VRAM-Resident Solver:
 *   - Simultaneous Cloth <-> Cloth, SoftBody <-> SoftBody, and Cloth <-> SoftBody two-way coupling!
 *   - Two-Domain Neural Optimizer (isolated RMS & step scale for Cloth [0..N_cloth) vs SoftBody [N_cloth..N))
 *   - Per-face Cloth material (mu, bulk, slope) & Per-tet SoftBody material (mu, lam)
 *   - Automatic surface vertex mask skips interior tet nodes in spatial hash broadphase
 *   - Zero-sync GPU-driven unified VT/EE contact + Motion-AABB DAT + GPU BVH body colliders
 */
#include "nedo_skin.h"

NEDO_EXPORT int nedo_gpu_release_mesh(uint64_t mesh_id) {
    if (mesh_id == 0) return 0;
    int released = 0;
    for (int i = 0; i < g_ocl_mesh_cap; ++i) {
        if (g_ocl_meshes[i].mesh_id == mesh_id) {
            if (!released && g_ocl.available && g_ocl.queue && g_ocl.clFinish) {
                g_ocl.clFinish(g_ocl.queue);
            }
            ocl_release_mesh_slot_buffers(&g_ocl_meshes[i]);
            ocl_reset_mesh_slot_meta(&g_ocl_meshes[i]);
            g_ocl_meshes[i].is_transient = 0;
            released = 1;
        }
    }
    if (g_ocl_scratch_mesh.mesh_id == mesh_id) {
        if (!released && g_ocl.available && g_ocl.queue && g_ocl.clFinish) {
            g_ocl.clFinish(g_ocl.queue);
        }
        ocl_release_mesh_slot_buffers(&g_ocl_scratch_mesh);
        ocl_reset_mesh_slot_meta(&g_ocl_scratch_mesh);
        g_ocl_scratch_mesh.is_transient = 1;
        released = 1;
    }
    ocl_invalidate_mesh_aux(mesh_id);
    ocl_skin_release_mesh(mesh_id, released);
    return 0;
}

static cl_int ocl_checkpoint_frame(NedoOclMeshSlot *ms, int restore) {
    if (g_ocl_work.bend_mesh_id == ms->mesh_id && g_ocl_work.d_bend_memory) {
        cl_mem data = g_ocl_work.d_bend_memory, copy = g_ocl_work.d_bend_backup;
        cl_int status = g_ocl.clEnqueueCopyBuffer(g_ocl.queue, restore ? copy : data, restore ? data : copy,
            0, 0, (size_t)g_ocl_work.bend_count * 2 * sizeof(float), 0, NULL, NULL);
        if (status != CL_SUCCESS) return status;
    }
    cl_kernel k = g_ocl.k_frame_checkpoint;
    int n3 = 3*ms->N;
    int cuff = g_ocl_work.cuff_mesh_id == ms->mesh_id && g_ocl_work.cuff_n == ms->N && g_ocl_work.d_cuff_mu;
    cl_mem shear = cuff ? g_ocl_work.d_cuff_mu : ms->d_vel;
    cl_mem scales = ms->ls_which ? ms->d_ls_b : ms->d_ls_a;
    cl_int err = g_ocl.clSetKernelArg(k, 0, sizeof(int), &n3);
    err |= g_ocl.clSetKernelArg(k, 1, sizeof(int), &restore);
    err |= g_ocl.clSetKernelArg(k, 2, sizeof(int), &cuff);
    err |= g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &ms->d_pos);
    err |= g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &ms->d_vel);
    err |= g_ocl.clSetKernelArg(k, 5, sizeof(cl_mem), &ms->d_prev_vel);
    err |= g_ocl.clSetKernelArg(k, 6, sizeof(cl_mem), &ms->d_last_grad);
    err |= g_ocl.clSetKernelArg(k, 7, sizeof(cl_mem), &ms->d_last_upd);
    err |= g_ocl.clSetKernelArg(k, 8, sizeof(cl_mem), &scales);
    err |= g_ocl.clSetKernelArg(k, 9, sizeof(cl_mem), &shear);
    err |= g_ocl.clSetKernelArg(k,10, sizeof(cl_mem), &g_ocl_work.d_checkpoint);
    size_t lsz=128, gsz=ocl_round_up((size_t)n3,lsz);
    if (err != CL_SUCCESS) return err;
    return g_ocl.clEnqueueNDRangeKernel(g_ocl.queue,k,1,NULL,&gsz,&lsz,0,NULL,NULL);
}

NEDO_EXPORT int nedo_gpu_step_frame_v4(
    uint64_t mesh_id, uint64_t geom_version, uint64_t state_version, uint64_t weights_id,
    int num_cloth_verts, int num_cloth_faces,
    int substeps, int iterations, int init_mode, int reuse_contacts, int readback_full,
    int N, int W, int num_neighbors,
    float *pos_io, float *vel_io, float *prev_vel_io,
    float *last_grad_io, float *last_update_io, float *log_scale6_io,
    const float *mass, const uint8_t *pinned, int has_pin_targets,
    const float *pin_prev_full, const float *pin_curr_full,
    const int32_t *neighbors, const int32_t *row_ptr,
    /* Unified collision surface (cloth faces first, then softbody boundary faces) + Cloth elasticity */
    int num_faces, const int32_t *faces, const float *dm_inv, const float *area, const float *cloth_face_mat,
    int num_edges, const int32_t *edges,
    int num_vt_filter, const int64_t *vt_filter,
    int num_ee_filter, const int64_t *ee_filter,
    int num_hinges, const int32_t *hinges, const float *bending_weight,
    int num_stitches, const int32_t *stitch_indices, const float *stitch_ratios, float stitch_stiffness,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    /* Tet topology + optional per-tet Lame parameters */
    int num_tets, const int32_t *tets, const float *tet_dm_inv, const float *tet_volume, const float *tet_lame,
    float tet_mu, float tet_lam,
    /* Physics + Wind + Body Collider + Unified Self-Collision/DAT params */
    float dt, float damping_rate, float gravity_mag, const float *gravity_vec,
    const float *wind_dir, float wind_strength,
    int use_gpu_colliders, float body_radius, float body_stiffness, float friction, float friction_eps,
    int enable_sc, int enable_dat, float sc_radius, float sc_stiffness, float sc_friction,
    float query_radius, float dat_gamma, float edge_eps,
    /* Weights */
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2
) {
    if (W > 512 || N <= 0 || substeps <= 0 || iterations <= 0 ||
        !pos_io || !vel_io || !prev_vel_io || !last_grad_io || !last_update_io || !log_scale6_io ||
        !mass || !pinned || !row_ptr || !gravity_vec || !nedo_ocl_init()) return -1;
    const float *w_ptrs[24] = {
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    };
    if (!ocl_sync_weights(weights_id, W, w_ptrs)) return ocl_fail_pending();
    int do_sc = (enable_sc && sc_stiffness > 0.0f && num_faces > 0) ? 1 : 0;
    int any_col = (g_ocl_col.active || g_ocl_col_static.active) ? 1 : 0;
    int do_col = (use_gpu_colliders && any_col && body_stiffness > 0.0f) ? 2 : 0;
    NedoSkin *skin = (do_col && num_tets > 0) ? ocl_skin_find(mesh_id) : NULL;
    int do_skin = (skin != NULL && skin->N == N) ? 1 : 0;
    if (do_skin && num_cloth_verts == 0) do_col = 0;
    if (!ocl_ensure_work(N, W, do_col, do_sc, num_faces, num_edges)) return ocl_fail_pending();

    NedoOclMeshSlot *ms = ocl_sync_mesh_slot(
        mesh_id, geom_version, N, num_cloth_verts, num_cloth_faces, num_neighbors,
        num_faces, num_edges, num_hinges, num_stitches, num_tets, num_vt_filter, num_ee_filter,
        mass, pinned, neighbors, row_ptr,
        faces, edges, vt_filter, ee_filter, dm_inv, area, cloth_face_mat, hinges, bending_weight,
        stitch_indices, stitch_ratios, tets, tet_dm_inv, tet_volume, tet_lame
    );
    if (!ms) return ocl_fail_pending();

    size_t s3 = (size_t)N * 3 * sizeof(float);
    cl_int err = CL_SUCCESS;

    /* Persistent VRAM state: upload ONLY on state_version change (or transient/stateless calls).
     * Overflow scratch slots always force full readback from frame 1 so state is never lost. */
    int need_full_readback = (readback_full || state_version == 0 || ms->is_transient) ? 1 : 0;
    int state_resident = (!ms->is_transient && state_version != 0 && ms->state_version == state_version);
    if (!state_resident) {
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_pos,       CL_FALSE, 0, s3, pos_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_vel,       CL_FALSE, 0, s3, vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_prev_vel,  CL_FALSE, 0, s3, prev_vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_last_grad, CL_FALSE, 0, s3, last_grad_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_last_upd,  CL_FALSE, 0, s3, last_update_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, ms->d_ls_a,      CL_FALSE, 0, 6 * sizeof(float), log_scale6_io, 0, NULL, NULL);
        ms->ls_which = 0;
        ms->state_version = 0;
        ms->state_vram_only = 0;
    }

    if (has_pin_targets && pin_curr_full) {
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_pin_curr, CL_FALSE, 0, s3, pin_curr_full, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_pin_prev, CL_FALSE, 0, s3,
                                          pin_prev_full ? pin_prev_full : pin_curr_full, 0, NULL, NULL);
    }

    float damping = (damping_rate > 0.0f) ? expf(-damping_rate * dt) : 1.0f;
    float dt_damp = dt * damping, dt2 = dt * dt, g_mag_dt2 = gravity_mag * dt2;
    float gsx = gravity_vec[0] * dt2, gsy = gravity_vec[1] * dt2, gsz = gravity_vec[2] * dt2;
    float inv_dt = 1.0f / dt, inv_substeps = 1.0f / (float)substeps;
    int col_all_static = (!g_ocl_col.active || g_ocl_col.is_static) ? 1 : 0;
    float cull_radius = col_all_static ? (body_radius * 8.0f) : (body_radius * 10.0f);
    float min_cull = col_all_static ? 0.06f : (0.06f + 4.0f * dt);
    if (cull_radius < min_cull) cull_radius = min_cull;

    /* Exact axis-aligned max & mean edge extent (official NeDO hash_kernels formula, +30% within-frame margin) */
    float max_axis_ext = 0.0f;
    float mean_axis_ext = 0.0f;
    if (do_sc && num_edges > 0 && edges) {
        double sum_ext = 0.0;
        for (int e = 0; e < num_edges; ++e) {
            const float *p0 = pos_io + (size_t)edges[e * 2 + 0] * 3;
            const float *p1 = pos_io + (size_t)edges[e * 2 + 1] * 3;
            float dx = fabsf(p1[0] - p0[0]);
            float dy = fabsf(p1[1] - p0[1]);
            float dz = fabsf(p1[2] - p0[2]);
            float m = dx > dy ? dx : dy;
            if (dz > m) m = dz;
            if (m > max_axis_ext) max_axis_ext = m;
            sum_ext += (double)m;
        }
        mean_axis_ext = (float)(sum_ext / (double)num_edges);
        max_axis_ext *= 1.30f;
    }

    int use_body_bp = (do_sc && g_ocl_work.no_self_active &&
                       g_ocl_work.no_self_mesh_id == ms->mesh_id &&
                       g_ocl_work.no_self_n == N &&
                       g_ocl_work.d_no_self_body != NULL &&
                       g_ocl_work.no_self_num_bodies >= 1 &&
                       (g_ocl_work.no_self_num_bodies + 1) <= 256) ? 1 : 0;

    /* One-time per-mesh check: if pure multi-body soft bodies have contiguous vert/face/edge ranges,
     * upload compact body_ranges[256*6] once to unlock zero-hash shared-memory pairwise narrowphase! */
    if (use_body_bp && !g_ocl_work.no_self_has_zero && g_ocl_work.host_no_self_body != NULL &&
        (g_ocl_work.pair_bp_mesh_id != ms->mesh_id || g_ocl_work.pair_bp_geom_version != ms->geom_version)) {
        int B = g_ocl_work.no_self_num_bodies;
        int32_t ranges[256 * 6];
        int32_t vcnt[256], fcnt[256], ecnt[256];
        for (int b = 0; b <= B; ++b) {
            ranges[b*6+0] = N; ranges[b*6+1] = 0;
            ranges[b*6+2] = num_faces; ranges[b*6+3] = 0;
            ranges[b*6+4] = num_edges; ranges[b*6+5] = 0;
            vcnt[b] = fcnt[b] = ecnt[b] = 0;
        }
        int ok_c = 1;
        const int32_t *nsb = g_ocl_work.host_no_self_body;
        for (int i = 0; i < N; ++i) {
            int b = nsb[i];
            if (b < 1 || b > B) { ok_c = 0; break; }
            if (i < ranges[b*6+0]) ranges[b*6+0] = i;
            if (i + 1 > ranges[b*6+1]) ranges[b*6+1] = i + 1;
            vcnt[b]++;
        }
        if (ok_c && faces) {
            for (int f = 0; f < num_faces; ++f) {
                int b0 = nsb[faces[f*3+0]], b1 = nsb[faces[f*3+1]], b2 = nsb[faces[f*3+2]];
                if (b0 < 1 || b0 > B || b0 != b1 || b0 != b2) { ok_c = 0; break; }
                if (f < ranges[b0*6+2]) ranges[b0*6+2] = f;
                if (f + 1 > ranges[b0*6+3]) ranges[b0*6+3] = f + 1;
                fcnt[b0]++;
            }
        }
        if (ok_c && edges && num_edges > 0) {
            for (int e = 0; e < num_edges; ++e) {
                int b0 = nsb[edges[e*2+0]], b1 = nsb[edges[e*2+1]];
                if (b0 < 1 || b0 > B || b0 != b1) { ok_c = 0; break; }
                if (e < ranges[b0*6+4]) ranges[b0*6+4] = e;
                if (e + 1 > ranges[b0*6+5]) ranges[b0*6+5] = e + 1;
                ecnt[b0]++;
            }
        }
        if (ok_c) {
            for (int b = 1; b <= B; ++b) {
                if ((vcnt[b] > 0 && ranges[b*6+1] - ranges[b*6+0] != vcnt[b]) ||
                    (fcnt[b] > 0 && ranges[b*6+3] - ranges[b*6+2] != fcnt[b]) ||
                    (ecnt[b] > 0 && ranges[b*6+5] - ranges[b*6+4] != ecnt[b])) {
                    ok_c = 0; break;
                }
                if (vcnt[b] == 0) { ranges[b*6+0] = 0; ranges[b*6+1] = 0; }
                if (fcnt[b] == 0) { ranges[b*6+2] = 0; ranges[b*6+3] = 0; }
                if (ecnt[b] == 0) { ranges[b*6+4] = 0; ranges[b*6+5] = 0; }
            }
        }
        g_ocl_work.pair_bp_mesh_id = ms->mesh_id;
        g_ocl_work.pair_bp_geom_version = ms->geom_version;
        g_ocl_work.pair_bp_valid = 0;
        if (ok_c && ocl_upload_ro(&g_ocl_work.d_body_ranges, &g_ocl_work.cap_body_ranges,
                                  ranges, (size_t)(B + 1) * 6 * sizeof(int32_t), CL_TRUE)) {
            g_ocl_work.pair_bp_valid = 1;
        }
    }

    int use_ogc = (use_body_bp && !g_ocl_work.no_self_has_zero &&
                   g_ocl_work.pair_bp_valid && g_ocl_work.d_ogc_r != NULL) ? 1 : 0;
    int initial_ls = ms->ls_which, replayed = 0;
    if (do_sc) {
        if (!ocl_ensure_buf(&g_ocl_work.d_checkpoint, &g_ocl_work.cap_checkpoint,
                            6*s3 + 6*sizeof(float), CL_MEM_READ_WRITE)) return ocl_fail_pending();
        err |= ocl_checkpoint_frame(ms, 0);
        if (err != CL_SUCCESS) return ocl_fail_pending();
    }
retry_contacts:
    ;
    int sc_can_reuse = (!replayed && !ac9_dat_batches && do_sc && enable_dat && reuse_contacts && state_resident &&
                        g_ocl_work.sc_owner_mesh == mesh_id &&
                        g_ocl_work.sc_owner_state == state_version &&
                        fabsf(g_ocl_work.sc_owner_radius - query_radius) < 1e-6f &&
                        (!use_ogc || g_ocl_work.ogc_valid));
    if (do_sc) {
        static const int32_t zero1 = 0;
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_flag_a,      CL_FALSE, 0, sizeof(int32_t), &zero1, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_flag_b,      CL_FALSE, 0, sizeof(int32_t), &zero1, 0, NULL, NULL);
        err |= g_ocl.clEnqueueWriteBuffer(g_ocl.queue, g_ocl_work.d_sc_overflow, CL_FALSE, 0, sizeof(int32_t), &zero1, 0, NULL, NULL);
    }

    cl_mem ls_in  = (ms->ls_which == 0) ? ms->d_ls_a : ms->d_ls_b;
    cl_mem ls_out = (ms->ls_which == 0) ? ms->d_ls_b : ms->d_ls_a;
    int sc_initialized = sc_can_reuse ? 1 : 0;

    for (int s = 0; s < substeps; ++s) {
        float alpha = (float)(s + 1) * inv_substeps;

        /* 1. GPU Body Collider BVH query */
        if (do_col > 0) {
            err |= ocl_enqueue_body_query_gpu(N, ms->d_pos, alpha, inv_substeps, cull_radius, body_radius,
                do_skin ? num_cloth_verts : N, 0, g_ocl_work.d_body_pts, g_ocl_work.d_body_disp, g_ocl_work.d_body_nrm);
        }

        /* 2. Predict inertial & target (with smooth substep pin interpolation!) */
        cl_mem pred_target = (do_sc && enable_dat) ? g_ocl_work.d_target : g_ocl_work.d_candidate;
        {
            cl_kernel k = g_ocl.k_predict_substep;
            g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &ms->d_pos);
            g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &ms->d_vel);
            g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &ms->d_prev_vel);
            g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &ms->d_pinned);
            g_ocl.clSetKernelArg(k, 5,  sizeof(int),    &has_pin_targets);
            g_ocl.clSetKernelArg(k, 6,  sizeof(cl_mem), &g_ocl_work.d_pin_prev);
            g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_pin_curr);
            g_ocl.clSetKernelArg(k, 8,  sizeof(float),  &alpha);
            g_ocl.clSetKernelArg(k, 9,  sizeof(float),  &dt);
            g_ocl.clSetKernelArg(k, 10, sizeof(float),  &dt_damp);
            g_ocl.clSetKernelArg(k, 11, sizeof(float),  &g_mag_dt2);
            g_ocl.clSetKernelArg(k, 12, sizeof(float),  &gsx);
            g_ocl.clSetKernelArg(k, 13, sizeof(float),  &gsy);
            g_ocl.clSetKernelArg(k, 14, sizeof(float),  &gsz);
            g_ocl.clSetKernelArg(k, 15, sizeof(int),    &init_mode);
            g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &g_ocl_work.d_inertial);
            g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &pred_target);
            int limit = g_ocl_work.limit_mesh_id==ms->mesh_id && g_ocl_work.limit_n==N && g_ocl_work.limit_num==num_neighbors && g_ocl_work.d_limit;
            cl_mem lengths=limit?g_ocl_work.d_limit:ms->d_mass;
            err |= g_ocl.clSetKernelArg(k,18,sizeof(int),&limit);
            err |= g_ocl.clSetKernelArg(k,19,sizeof(cl_mem),&ms->d_neighbors);
            err |= g_ocl.clSetKernelArg(k,20,sizeof(cl_mem),&ms->d_row_ptr);
            err |= g_ocl.clSetKernelArg(k,21,sizeof(cl_mem),&lengths);
            err |= g_ocl.clSetKernelArg(k,22,sizeof(cl_mem),&ms->d_mass);
            err |= g_ocl.clSetKernelArg(k,23,sizeof(cl_mem),&g_ocl_work.d_candidate);
            /* This is strictly manual cloth input, never rest or smoothing goals. */
            int pulling = (init_mode & 256) && g_ocl_work.grab_active &&
                          g_ocl_work.grab_mesh_id == ms->mesh_id && g_ocl_work.d_grab_tgt_k;
            cl_mem pull = pulling ? g_ocl_work.d_grab_tgt_k : ms->d_pos;
            err |= g_ocl.clSetKernelArg(k,24,sizeof(int),&pulling);
            err |= g_ocl.clSetKernelArg(k,25,sizeof(cl_mem),&pull);
            err |= g_ocl.clSetKernelArg(k,26,sizeof(int),&do_col);
            err |= g_ocl.clSetKernelArg(k,27,sizeof(cl_mem),&g_ocl_work.d_body_pts);
            err |= g_ocl.clSetKernelArg(k,28,sizeof(cl_mem),&g_ocl_work.d_body_nrm);
            err |= g_ocl.clSetKernelArg(k,29,sizeof(float),&body_radius);
            size_t lsz = 128, gsz_n = ocl_round_up((size_t)N, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_n, &lsz, 0, NULL, NULL);
        }

        /* 3. Zero-sync fused unified surface broadphase + OGC-adaptive DAT projection of prediction */
        if (do_sc) {
            if (enable_dat) {
                int moving = (init_mode & 8) != 0;
                if (moving || ac9_dat_batches || !sc_initialized || !reuse_contacts) {
                    err |= ocl_enqueue_detect_sc_async(ms, moving ? g_ocl_work.d_candidate : ms->d_pos, query_radius, max_axis_ext, mean_axis_ext, dat_gamma, use_ogc, g_ocl_work.d_flag_a, 0);
                    sc_initialized = 1;
                }
                if (use_body_bp) {
                    /* Swept body AABB across [d_pos, d_target] with +25mm cushion lets isolated bodies bypass DAT clamping safely. */
                    err |= ocl_enqueue_body_aabb_mark(
                        ms, ms->d_pos, 1, g_ocl_work.d_target, query_radius + 0.025f,
                        g_ocl_work.d_pred_body_active, g_ocl_work.d_sc_body_ibox,
                        g_ocl_work.d_pred_body_any, g_ocl_work.d_flag_a, 0, 0, 0, 0
                    );
                }
                if (!moving) err |= g_ocl.clEnqueueCopyBuffer(g_ocl.queue, ms->d_pos, g_ocl_work.d_candidate, 0, 0, s3, 0, NULL, NULL);
                /* OGC per-vertex safe radii let non-contacting vertices finish in 1 pass; contacting vertices
                 * are covered in 3-4 conditional passes (vs 6 global passes for general cloth). */
                int n_dp = use_ogc ? ((query_radius >= 0.020f) ? 3 : 4) : 6;
                if(ac9_dat_batches) n_dp=ac9_dat_batches;
                n_dp += (init_mode >> 4) & 15;
                for (int dp = 0; dp < n_dp; ++dp) {
                    cl_mem f_in  = (dp & 1) ? g_ocl_work.d_flag_b : g_ocl_work.d_flag_a;
                    cl_mem f_out = (dp & 1) ? g_ocl_work.d_flag_a : g_ocl_work.d_flag_b;
                    int cond = (dp == 0) ? 0 : 1;
                    err |= ocl_enqueue_dat_pred_async(
                        ms, g_ocl_work.d_target, g_ocl_work.d_candidate, query_radius, dat_gamma,
                        f_in, f_out, cond, use_body_bp, use_ogc, 0
                    );
                    if (!ac9_dat_batches || dp+1<n_dp)
                        err |= ocl_enqueue_detect_sc_async(ms, g_ocl_work.d_candidate, query_radius, max_axis_ext, mean_axis_ext, dat_gamma, use_ogc, f_out, 1);
                }
            } else {
                err |= ocl_enqueue_detect_sc_async(ms, g_ocl_work.d_candidate, query_radius, max_axis_ext, mean_axis_ext, dat_gamma, use_ogc, g_ocl_work.d_flag_a, 0);
            }
        }

        /* 4. Run all iterations in VRAM with zero host synchronization */
        err |= ocl_enqueue_iterations(
            ms, iterations, N, num_cloth_verts, W, num_cloth_faces, num_hinges, num_tets, num_stitches,
            cloth_mu, cloth_bulk, cloth_slope, stitch_stiffness, tet_mu, tet_lam,
            dt, gravity_vec, wind_dir, wind_strength,
            do_col, body_radius, body_stiffness, friction, friction_eps,
            do_sc, enable_dat, sc_radius, sc_stiffness, sc_friction, query_radius, max_axis_ext, mean_axis_ext, dat_gamma, edge_eps,
            use_body_bp, use_ogc, reuse_contacts,
            has_pin_targets, alpha, ms->d_pos, ms->d_last_grad, ms->d_last_upd, &ls_in, &ls_out
        );

        /* Keep the last certified position intact. Reuse predictor scratch
         * for the requested position and the non-kinetic normal offset. */
        int project = num_stitches > 0 && stitch_stiffness > 0.f && ms->d_seam_mate;
        int stabilize = (init_mode & 4) != 0;
        int guard = do_sc && enable_dat && (project || do_col || do_skin || stabilize);
        cl_mem base = g_ocl_work.d_candidate, proposal = g_ocl_work.d_target;
        cl_mem split = g_ocl_work.d_inertial;
        if (do_skin) {
            base = g_ocl_work.d_proposed;
            err |= g_ocl.clEnqueueCopyBuffer(g_ocl.queue, g_ocl_work.d_candidate, base, 0, 0, s3, 0, NULL, NULL);
            err |= ocl_project_surface(skin, ms->d_pos, base, alpha, inv_substeps,
                                       cull_radius, body_radius, body_stiffness, friction);
        }
        for (int pass=0; pass<2; ++pass) {
            cl_kernel k = pass ? g_ocl.k_commit_substep : g_ocl.k_project_substep;
            cl_mem history = pass ? ms->d_prev_vel : proposal;
            cl_mem input = pass ? (guard ? g_ocl_work.d_candidate : proposal) : base;
            err |= g_ocl.clSetKernelArg(k, 0,  sizeof(int),    &N);
            err |= g_ocl.clSetKernelArg(k, 1,  sizeof(cl_mem), &ms->d_pos);
            err |= g_ocl.clSetKernelArg(k, 2,  sizeof(cl_mem), &ms->d_vel);
            err |= g_ocl.clSetKernelArg(k, 3,  sizeof(cl_mem), &history);
            err |= g_ocl.clSetKernelArg(k, 4,  sizeof(cl_mem), &input);
            err |= g_ocl.clSetKernelArg(k, 5,  sizeof(float),  &inv_dt);
            err |= g_ocl.clSetKernelArg(k, 6,  sizeof(int),    &do_col);
            err |= g_ocl.clSetKernelArg(k, 7,  sizeof(cl_mem), &g_ocl_work.d_body_pts);
            err |= g_ocl.clSetKernelArg(k, 8,  sizeof(cl_mem), &g_ocl_work.d_body_disp);
            err |= g_ocl.clSetKernelArg(k, 9,  sizeof(cl_mem), &g_ocl_work.d_body_nrm);
            err |= g_ocl.clSetKernelArg(k, 10, sizeof(float),  &body_radius);
            if (pass == 0) err |= g_ocl.clSetKernelArg(k, 11, sizeof(cl_mem), &split);
            else err |= g_ocl.clSetKernelArg(k, 11, sizeof(int), &do_sc);
            err |= g_ocl.clSetKernelArg(k, 12, sizeof(float),  &dt);
            err |= g_ocl.clSetKernelArg(k, 13, sizeof(cl_mem), &ms->d_pinned);
            int has_cuff = g_ocl_work.cuff_mesh_id == ms->mesh_id && g_ocl_work.cuff_n == N && g_ocl_work.d_cuff_mu;
            cl_mem cuff_buf = has_cuff ? g_ocl_work.d_cuff_mu : ms->d_mass;
            err |= g_ocl.clSetKernelArg(k, 14, sizeof(int), &has_cuff);
            err |= g_ocl.clSetKernelArg(k, 15, sizeof(cl_mem), &cuff_buf);
            if (!pass) {
                cl_mem mates = project ? ms->d_seam_mate : ms->d_mass;
                err |= g_ocl.clSetKernelArg(k, 16, sizeof(int), &project);
                err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &mates);
                err |= g_ocl.clSetKernelArg(k, 18, sizeof(cl_mem), &ms->d_mass);
                err |= g_ocl.clSetKernelArg(k, 19, sizeof(int), &stabilize);
            } else {
                err |= g_ocl.clSetKernelArg(k, 16, sizeof(cl_mem), &proposal);
                err |= g_ocl.clSetKernelArg(k, 17, sizeof(cl_mem), &split);
            }
            size_t lsz = 128, gsz_n = ocl_round_up((size_t)N, lsz);
            err |= g_ocl.clEnqueueNDRangeKernel(g_ocl.queue, k, 1, NULL, &gsz_n, &lsz, 0, NULL, NULL);
            if (!pass && guard) {
                err |= ocl_enqueue_dat_pred_async(ms, proposal, g_ocl_work.d_candidate,
                    query_radius, dat_gamma, g_ocl_work.d_flag_a, g_ocl_work.d_flag_b,
                    0, use_body_bp, use_ogc, project);
                /* A weld may need more than the remaining query radius.
                 * Only refresh on device if the first pass exhausted it. */
                if (project || !ac9_dat_batches) {
                    err |= ocl_enqueue_detect_sc_async(ms, g_ocl_work.d_candidate, query_radius,
                        max_axis_ext, mean_axis_ext, dat_gamma, use_ogc, g_ocl_work.d_flag_b, 1);
                    if (project) err |= ocl_enqueue_dat_pred_async(ms, proposal, g_ocl_work.d_candidate,
                        query_radius, dat_gamma, g_ocl_work.d_flag_b, g_ocl_work.d_flag_a,
                        1, use_body_bp, use_ogc, project);
                }
            }
        }
    }

    ms->ls_which = (ls_in == ms->d_ls_a) ? 0 : 1;
    if (do_sc) {
        g_ocl_work.sc_owner_mesh = (!ms->is_transient && state_version != 0 && reuse_contacts) ? mesh_id : 0;
        g_ocl_work.sc_owner_state = state_version;
        g_ocl_work.sc_owner_radius = query_radius;
        g_ocl_work.ogc_valid = use_ogc;
    }

    /* SINGLE blocking readback at end of frame! (includes non-blocking overflow check at zero extra sync cost) */
    int32_t sc_ovf = 0;
    if (do_sc) {
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, g_ocl_work.d_sc_overflow, CL_FALSE, 0, sizeof(int32_t), &sc_ovf, 0, NULL, NULL);
    }
    if (need_full_readback) {
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_pos,       CL_FALSE, 0, s3, pos_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_vel,       CL_FALSE, 0, s3, vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_prev_vel,  CL_FALSE, 0, s3, prev_vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_last_grad, CL_FALSE, 0, s3, last_grad_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_last_upd,  CL_FALSE, 0, s3, last_update_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ls_in,           CL_TRUE,  0, 6 * sizeof(float), log_scale6_io, 0, NULL, NULL);
    } else {
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_pos, CL_TRUE, 0, s3, pos_io, 0, NULL, NULL);
    }
    /* A rejected final read is not a fence for the pending host buffers. */
    if (err != CL_SUCCESS) {
        g_ocl.clFinish(g_ocl.queue);
        ms->state_version = 0;
        ms->state_vram_only = 0;
    } else if (ms->is_transient || state_version == 0) {
        ms->state_version = 0;
        ms->state_vram_only = 0;
    } else {
        ms->state_version = state_version;
        ms->state_vram_only = need_full_readback ? 0 : 1;
    }
    g_ocl_col.bvh_in_flight = 0;
    g_ocl_col_static.bvh_in_flight = 0;
    if (sc_ovf) {
        /* Never publish a frame solved with a partial pair list. The usual
         * path keeps one fence. Only an overflow incurs this second read. */
        g_ocl_work.sc_owner_mesh = 0;
        g_ocl_work.ogc_valid = 0;
        ms->ls_which = initial_ls;
        ms->state_version = 0;
        ms->state_vram_only = 0;
        err |= ocl_checkpoint_frame(ms, 1);
        if (err != CL_SUCCESS) return ocl_fail_pending();
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_pos,       CL_FALSE, 0, s3, pos_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_vel,       CL_FALSE, 0, s3, vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_prev_vel,  CL_FALSE, 0, s3, prev_vel_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_last_grad, CL_FALSE, 0, s3, last_grad_io, 0, NULL, NULL);
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, ms->d_last_upd,  CL_FALSE, 0, s3, last_update_io, 0, NULL, NULL);
        cl_mem old_ls = initial_ls ? ms->d_ls_b : ms->d_ls_a;
        err |= g_ocl.clEnqueueReadBuffer(g_ocl.queue, old_ls, CL_TRUE, 0, 6*sizeof(float), log_scale6_io, 0, NULL, NULL);
        if (err != CL_SUCCESS) return ocl_fail_pending();
        if (!replayed && g_ocl_work.max_sc_pairs < 4194304) {
            int previous = g_ocl_work.max_sc_pairs;
            g_ocl_work.max_sc_pairs = previous > 2097152 ? 4194304 : 2*previous;
            if (ocl_ensure_work(N, W, do_col, do_sc, num_faces, num_edges)) {
                replayed = 1;
                goto retry_contacts;
            }
            g_ocl_work.max_sc_pairs = previous;
        }
        fprintf(stderr, "NeDO contact capacity exceeded. Restored the previous frame.\n");
        return -2;
    }
    return (err == CL_SUCCESS) ? 0 : -1;
}

/* Backwards-compatible v3 wrapper */
NEDO_EXPORT int nedo_gpu_step_frame_v3(
    uint64_t mesh_id, uint64_t geom_version, uint64_t state_version, uint64_t weights_id,
    int is_volumetric, int substeps, int iterations, int init_mode, int reuse_contacts, int readback_full,
    int N, int W, int num_neighbors,
    float *pos_io, float *vel_io, float *prev_vel_io,
    float *last_grad_io, float *last_update_io, float *log_scale_io,
    const float *mass, const uint8_t *pinned, int has_pin_targets,
    const float *pin_prev_full, const float *pin_curr_full,
    const int32_t *neighbors, const int32_t *row_ptr,
    int num_faces, const int32_t *faces, const float *dm_inv, const float *area,
    int num_edges, const int32_t *edges,
    int num_vt_filter, const int64_t *vt_filter,
    int num_ee_filter, const int64_t *ee_filter,
    int num_hinges, const int32_t *hinges, const float *bending_weight,
    int num_stitches, const int32_t *stitch_indices, const float *stitch_ratios, float stitch_stiffness,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    int num_tets, const int32_t *tets, const float *tet_dm_inv, const float *tet_volume,
    float tet_mu, float tet_lam,
    float dt, float damping_rate, float gravity_mag, const float *gravity_vec,
    const float *wind_dir, float wind_strength,
    int use_gpu_colliders, float body_radius, float body_stiffness, float friction, float friction_eps,
    int enable_sc, int enable_dat, float sc_radius, float sc_stiffness, float sc_friction,
    float query_radius, float dat_gamma, float edge_eps,
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2
) {
    if (!log_scale_io) return -1;
    float ls6[6] = {
        log_scale_io[0], log_scale_io[1], log_scale_io[2],
        log_scale_io[0], log_scale_io[1], log_scale_io[2]
    };
    int rc = nedo_gpu_step_frame_v4(
        mesh_id, geom_version, state_version, weights_id,
        is_volumetric ? 0 : N, is_volumetric ? 0 : num_faces,
        substeps, iterations, init_mode, reuse_contacts, readback_full,
        N, W, num_neighbors, pos_io, vel_io, prev_vel_io, last_grad_io, last_update_io, ls6,
        mass, pinned, has_pin_targets, pin_prev_full, pin_curr_full, neighbors, row_ptr,
        num_faces, faces, dm_inv, area, NULL,
        num_edges, edges, num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        num_hinges, hinges, bending_weight,
        num_stitches, stitch_indices, stitch_ratios, stitch_stiffness,
        cloth_mu, cloth_bulk, cloth_slope,
        num_tets, tets, tet_dm_inv, tet_volume, NULL, tet_mu, tet_lam,
        dt, damping_rate, gravity_mag, gravity_vec, wind_dir, wind_strength,
        use_gpu_colliders, body_radius, body_stiffness, friction, friction_eps,
        enable_sc, enable_dat, sc_radius, sc_stiffness, sc_friction, query_radius, dat_gamma, edge_eps,
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    );
    if (rc == 0) {
        int off = is_volumetric ? 3 : 0;
        log_scale_io[0] = ls6[off + 0];
        log_scale_io[1] = ls6[off + 1];
        log_scale_io[2] = ls6[off + 2];
    }
    return rc;
}

/* Backwards-compatible v2 wrapper */
NEDO_EXPORT int nedo_gpu_step_frame_v2(
    uint64_t mesh_id, uint64_t geom_version, uint64_t weights_id,
    int is_volumetric, int substeps, int iterations, int init_mode,
    int N, int W, int num_neighbors,
    float *pos_io, float *vel_io, float *prev_vel_io,
    float *last_grad_io, float *last_update_io, float *log_scale_io,
    const float *mass, const uint8_t *pinned, int has_pin_targets, const float *pin_target_full,
    const int32_t *neighbors, const int32_t *row_ptr,
    int num_faces, const int32_t *faces, const float *dm_inv, const float *area,
    int num_edges, const int32_t *edges,
    int num_vt_filter, const int64_t *vt_filter,
    int num_ee_filter, const int64_t *ee_filter,
    int num_hinges, const int32_t *hinges, const float *bending_weight,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    int num_tets, const int32_t *tets, const float *tet_dm_inv, const float *tet_volume,
    float tet_mu, float tet_lam,
    float dt, float damping_rate, float gravity_mag, const float *gravity_vec,
    int use_gpu_colliders, float body_radius, float body_stiffness, float friction, float friction_eps,
    int enable_sc, int enable_dat, float sc_radius, float sc_stiffness, float sc_friction,
    float query_radius, float dat_gamma, float edge_eps,
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2
) {
    return nedo_gpu_step_frame_v3(
        mesh_id, geom_version, 0ULL, weights_id,
        is_volumetric, substeps, iterations, init_mode, 1, 1,
        N, W, num_neighbors, pos_io, vel_io, prev_vel_io, last_grad_io, last_update_io, log_scale_io,
        mass, pinned, has_pin_targets, pin_target_full, pin_target_full, neighbors, row_ptr,
        num_faces, faces, dm_inv, area, num_edges, edges, num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        num_hinges, hinges, bending_weight, 0, NULL, NULL, 0.0f, cloth_mu, cloth_bulk, cloth_slope,
        num_tets, tets, tet_dm_inv, tet_volume, tet_mu, tet_lam,
        dt, damping_rate, gravity_mag, gravity_vec, NULL, 0.0f,
        use_gpu_colliders, body_radius, body_stiffness, friction, friction_eps,
        enable_sc, enable_dat, sc_radius, sc_stiffness, sc_friction, query_radius, dat_gamma, edge_eps,
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    );
}

/* Backwards-compatible d1 wrapper (used by test_nedo_32x32.c) */
NEDO_EXPORT int nedo_gpu_step_frame_d1(
    uint64_t mesh_id, uint64_t geom_version, uint64_t weights_id,
    int is_volumetric, int substeps, int iterations, int init_mode,
    int N, int W, int num_neighbors,
    float *pos_io, float *vel_io, float *prev_vel_io,
    float *last_grad_io, float *last_update_io, float *log_scale_io,
    const float *mass, const uint8_t *pinned, int has_pin_targets, const float *pin_target_full,
    const int32_t *neighbors, const int32_t *row_ptr,
    int num_faces, const int32_t *faces, const float *dm_inv, const float *area,
    int num_hinges, const int32_t *hinges, const float *bending_weight,
    float cloth_mu, float cloth_bulk, float cloth_slope,
    int num_tets, const int32_t *tets, const float *tet_dm_inv, const float *tet_volume,
    float tet_mu, float tet_lam,
    float dt, float damping_rate, float gravity_mag, const float *gravity_vec,
    const float *enc_w0, const float *enc_b0, const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b, const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b, const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2, const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0, const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0, const float *scl_w2, const float *scl_b2
) {
    return nedo_gpu_step_frame_v2(
        mesh_id, geom_version, weights_id, is_volumetric, substeps, iterations, init_mode,
        N, W, num_neighbors, pos_io, vel_io, prev_vel_io, last_grad_io, last_update_io, log_scale_io,
        mass, pinned, has_pin_targets, pin_target_full, neighbors, row_ptr,
        num_faces, faces, dm_inv, area, 0, NULL, 0, NULL, 0, NULL,
        num_hinges, hinges, bending_weight, cloth_mu, cloth_bulk, cloth_slope,
        num_tets, tets, tet_dm_inv, tet_volume, tet_mu, tet_lam,
        dt, damping_rate, gravity_mag, gravity_vec,
        0, 0.004f, 0.0f, 0.0f, 0.01f,
        0, 0, 0.002f, 0.0f, 0.0f, 0.012f, 0.85f, 1e-5f,
        enc_w0, enc_b0, enc_w2, enc_b2, b0_n1_w, b0_n1_b, b0_proj_w, b0_proj_b,
        b0_n2_w, b0_n2_b, b0_mlp_w0, b0_mlp_b0, b0_mlp_w2, b0_mlp_b2, out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2, scl_w0, scl_b0, scl_w2, scl_b2
    );
}

#endif /* NEDO_OCL_IMPL_H */
