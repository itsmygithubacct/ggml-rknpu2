// CPU stub of the librknnrt matmul API, used to test ggml-rknpu2 off-device.
//
// Deliberately strict, it fails the same way real hardware would:
//  - memory is NON COHERENT. The device only sees what rknn_mem_sync(TO_DEVICE)
//    pushed, and the CPU only sees what rknn_mem_sync(FROM_DEVICE) pulled back.
//    A missing sync gives wrong results instead of passing by luck. CPU writes that were
//    never synced are dirty cache lines: they are written back over whatever the NPU put
//    in memory, as a real cache does when it evicts them.
//  - after rknn_matmul_set_dynamic_shape every buffer must be attached again. A real
//    context that keeps an old one hangs until the driver's 6 s timeout.
//  - buffers can be views of one allocation (rknn_create_mem_from_fd), sharing its bytes.
//  - B really is stored in the (N/na, K/ka, na, ka) native layout and decoded
//    again at run time, so a K/N mix up between create and convert shows up.
//  - shapes that violate the selected chip limits are rejected by create.
//
// Chip is selected with GGML_RKNPU2_SOC, same variable the backend uses.

#include "rknn_api.h"
#include "rknn_matmul_api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <map>
#include <thread>
#include <mutex>
#include <string>
#include <vector>

// one allocation, as the NPU driver hands it out
struct stub_block {
    std::vector<uint8_t> host;   // what the CPU sees (virt_addr)
    std::vector<uint8_t> clean;  // host as of the last sync, anything else is a dirty cache line
    std::vector<uint8_t> device; // what the NPU sees
    int                  fd;
    int                  refs = 0;
};

// a buffer handle: a whole block or a view of part of one
struct stub_mem {
    stub_block * block;
    size_t       offset;
    size_t       size;
};

struct stub_ctx {
    rknn_matmul_info               info;
    std::vector<rknn_matmul_shape> shapes; // empty for a fixed shape context
    int                            M = 0;  // the shape in use
    rknn_core_mask                 core = RKNN_NPU_CORE_AUTO;
    rknn_tensor_mem *              A = nullptr;
    rknn_tensor_mem *              B = nullptr;
    rknn_tensor_mem *              C = nullptr;
};

static std::map<uint64_t, stub_ctx>            g_ctxs;
static std::map<rknn_tensor_mem *, stub_mem *> g_mems;
static std::map<int, stub_block *>             g_fds;
static int                                     g_next_fd = 100;
static uint64_t                                g_next = 1;

// the backend drives one context per NPU core in parallel, so the tables are shared
static std::mutex g_stub_mutex;

std::atomic<int> g_stub_runs{0};      // test visible counters
std::atomic<int> g_stub_work_runs{0}; // runs with M > 1, i.e. not the backend's startup self test
std::atomic<int> g_stub_core_mask{0}; // OR of every core mask that actually ran
std::atomic<int> g_stub_int8_runs{0}; // runs in int8

// ksplit: above this K the real B native layout is split into T segments (rknn_matmul_api.h),
// which this stub does not model. 0 means no documented split.
// cores: NPU cores of the chip, a mask naming any other core is refused.
// ka8, na8: the same alignment for int8, from rknn_matmul_api.h
struct stub_soc { const char * name; int ka; int na; int kmax; int ksplit; int cores; int ka8; int na8; };

static const stub_soc g_socs[] = {
    { "rk3588", 32, 16, 10240, 8192, 3, 32, 32 },
    { "rk3576", 32, 16, 10240, 4096, 2, 32, 32 },
    { "rk3566", 16,  8, 10240, 0,    1, 32, 16 },
    { "rk3568", 16,  8, 10240, 0,    1, 32, 16 },
    { "rk3562", 32,  8, 10240, 0,    1, 32, 16 },
};

static bool stub_is_int8(const rknn_matmul_info * info) {
    return info->type == RKNN_INT8_MM_INT8_TO_INT32;
}

std::atomic<int> g_stub_inflight{0};
std::atomic<int> g_stub_max_inflight{0}; // most runs active at once, shows real parallel dispatch

// STUB_REPORT=1 prints the run count at exit, so an end-to-end test can tell a model
// really went through the NPU path and not only through the CPU backend
static struct stub_report {
    ~stub_report() {
        if (getenv("STUB_REPORT")) {
            fprintf(stderr, "stub: %d matmul runs, %d with M > 1\n", g_stub_runs.load(), g_stub_work_runs.load());
        }
    }
} g_stub_report;

static stub_soc stub_get_soc(void) {
    const char * env = getenv("GGML_RKNPU2_SOC");
    std::string  id  = env ? env : "rk3588";
    for (const stub_soc & s : g_socs) {
        if (id.find(s.name) != std::string::npos) {
            return s;
        }
    }
    return g_socs[0];
}

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t man  = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) { man <<= 1; exp--; }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// index of element (k, n) inside the (N/na, K/ka, na, ka) native B buffer
static size_t native_index(int k, int n, int K, int ka, int na) {
    const int kb = k / ka, ko = k % ka;
    const int nb = n / na, no = n % na;
    return ((size_t)(nb * (K / ka) + kb) * na + no) * ka + ko;
}

extern "C" {

static void stub_attr(rknn_matmul_io_attr * io_attr, const rknn_matmul_info * info, int M, int K, int N) {
    const uint32_t es = stub_is_int8(info) ? 1 : 2;
    memset(io_attr, 0, sizeof(*io_attr));
    strcpy(io_attr->A.name, "A");
    io_attr->A.size = (uint32_t) M * K * es;
    io_attr->A.type = es == 1 ? RKNN_TENSOR_INT8 : RKNN_TENSOR_FLOAT16;
    strcpy(io_attr->B.name, "B");
    io_attr->B.size = (uint32_t) K * N * es;
    io_attr->B.type = es == 1 ? RKNN_TENSOR_INT8 : RKNN_TENSOR_FLOAT16;
    strcpy(io_attr->C.name, "C");
    io_attr->C.size = (uint32_t) M * N * 4;
    io_attr->C.type = es == 1 ? RKNN_TENSOR_INT32 : RKNN_TENSOR_FLOAT32;
}

// caller holds the mutex
static int stub_check(const rknn_matmul_info * info, int M, int K, int N) {
    const stub_soc soc = stub_get_soc();

    // fault injection: a board without the NPU driver, or without permission to open it
    if (const char * no_npu = getenv("STUB_NO_NPU")) {
        if (atoi(no_npu) != 0) return RKNN_ERR_DEVICE_UNAVAILABLE;
    }

    const bool int8 = stub_is_int8(info);
    if (info->type != RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32 && !int8) return RKNN_ERR_PARAM_INVALID;
    if (info->B_layout != RKNN_MM_LAYOUT_NATIVE)          return RKNN_ERR_PARAM_INVALID;
    if (info->AC_layout != RKNN_MM_LAYOUT_NORM)           return RKNN_ERR_PARAM_INVALID;
    if (M <= 0 || K <= 0 || N <= 0)                       return RKNN_ERR_PARAM_INVALID;
    if (K % (int8 ? soc.ka8 : soc.ka) != 0 || N % (int8 ? soc.na8 : soc.na) != 0) return RKNN_ERR_PARAM_INVALID;
    if (K > soc.kmax)                                     return RKNN_ERR_PARAM_INVALID;

    // fault injection: pretend the runtime refuses a shape the backend thought was fine
    if (const char * fail_k = getenv("STUB_FAIL_K")) {
        if (K == atoi(fail_k)) return RKNN_ERR_FAIL;
    }
    return RKNN_SUCC;
}

int rknn_matmul_create(rknn_matmul_ctx * ctx, rknn_matmul_info * info, rknn_matmul_io_attr * io_attr) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);

    const int err = stub_check(info, info->M, info->K, info->N);
    if (err != RKNN_SUCC) return err;

    stub_ctx sc;
    sc.info = *info;
    sc.M    = info->M;
    stub_attr(io_attr, info, info->M, info->K, info->N);

    *ctx = g_next++;
    g_ctxs[*ctx] = sc;
    return RKNN_SUCC;
}

int rknn_matmul_create_dynamic_shape(rknn_matmul_ctx * ctx, rknn_matmul_info * info, int shape_num,
                                     rknn_matmul_shape dynamic_shapes[], rknn_matmul_io_attr io_attrs[]) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);

    // fault injection: an older runtime without dynamic shapes
    if (const char * no_dyn = getenv("STUB_NO_DYNAMIC")) {
        if (atoi(no_dyn) != 0) return RKNN_ERR_FAIL;
    }
    if (shape_num <= 0) return RKNN_ERR_PARAM_INVALID;

    stub_ctx sc;
    sc.info = *info;
    for (int i = 0; i < shape_num; i++) {
        const rknn_matmul_shape & sh = dynamic_shapes[i];
        // only M may change
        if (sh.K != dynamic_shapes[0].K || sh.N != dynamic_shapes[0].N) return RKNN_ERR_PARAM_INVALID;
        const int err = stub_check(info, sh.M, sh.K, sh.N);
        if (err != RKNN_SUCC) return err;
        stub_attr(&io_attrs[i], info, sh.M, sh.K, sh.N);
        sc.shapes.push_back(sh);
    }
    sc.info.K = dynamic_shapes[0].K;
    sc.info.N = dynamic_shapes[0].N;
    sc.M      = dynamic_shapes[0].M;

    *ctx = g_next++;
    g_ctxs[*ctx] = sc;
    return RKNN_SUCC;
}

int rknn_matmul_set_dynamic_shape(rknn_matmul_ctx ctx, rknn_matmul_shape * shape) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) return RKNN_ERR_CTX_INVALID;
    stub_ctx & sc = it->second;
    for (const rknn_matmul_shape & sh : sc.shapes) {
        if (sh.M == shape->M && sh.K == shape->K && sh.N == shape->N) {
            sc.M = sh.M;
            // the buffers attached for the old shape are no longer valid
            sc.A = sc.B = sc.C = nullptr;
            return RKNN_SUCC;
        }
    }
    return RKNN_ERR_PARAM_INVALID;
}

int rknn_matmul_set_io_mem(rknn_matmul_ctx ctx, rknn_tensor_mem * mem, rknn_matmul_tensor_attr * attr) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) return RKNN_ERR_CTX_INVALID;
    auto mit = g_mems.find(mem);
    if (mit == g_mems.end()) return RKNN_ERR_PARAM_INVALID;
    if (mit->second->size < attr->size) return RKNN_ERR_PARAM_INVALID;

    if      (strcmp(attr->name, "A") == 0) it->second.A = mem;
    else if (strcmp(attr->name, "B") == 0) it->second.B = mem;
    else if (strcmp(attr->name, "C") == 0) it->second.C = mem;
    else return RKNN_ERR_PARAM_INVALID;
    return RKNN_SUCC;
}

int rknn_matmul_set_core_mask(rknn_matmul_ctx ctx, rknn_core_mask mask) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) return RKNN_ERR_CTX_INVALID;

    // fault injection: a runtime that does not support the matmul core mask on this chip
    const char * no_mask = getenv("STUB_NO_CORE_MASK");
    if (no_mask && atoi(no_mask) != 0) return RKNN_ERR_FAIL;

    const stub_soc soc = stub_get_soc();
    if (soc.cores < 2) return RKNN_ERR_FAIL;
    if ((int) mask & ~((1 << soc.cores) - 1)) return RKNN_ERR_PARAM_INVALID;
    it->second.core = mask;
    return RKNN_SUCC;
}

// dirty CPU cache lines of a range reach memory, over whatever the device wrote there
static void stub_write_back(stub_block * b, size_t off, size_t n) {
    for (size_t i = off; i < off + n; i++) {
        if (b->host[i] != b->clean[i]) {
            b->device[i] = b->host[i];
        }
    }
}

int rknn_matmul_run(rknn_matmul_ctx ctx) {
    const uint8_t * A;
    const uint8_t * B;
    uint8_t *       C;
    stub_mem *      Cm;
    int             M, K, N;
    bool            int8;
    rknn_core_mask  core;
    {
        std::lock_guard<std::mutex> lock(g_stub_mutex);

        auto it = g_ctxs.find(ctx);
        if (it == g_ctxs.end()) return RKNN_ERR_CTX_INVALID;
        stub_ctx & sc = it->second;
        // a real NPU waits for the 6 s job timeout here
        if (!sc.A || !sc.B || !sc.C) return RKNN_ERR_TIMEOUT;

        M = sc.M; K = sc.info.K; N = sc.info.N;
        int8 = stub_is_int8(&sc.info);
        core = sc.core;

        // the device reads its own copy, not whatever the CPU last wrote
        const stub_mem * a = g_mems.find(sc.A)->second;
        const stub_mem * b = g_mems.find(sc.B)->second;
        Cm = g_mems.find(sc.C)->second;
        A  = a->block->device.data() + a->offset;
        B  = b->block->device.data() + b->offset;
        C  = Cm->block->device.data() + Cm->offset;
    }

    const stub_soc soc = stub_get_soc();
    const int      ka  = int8 ? soc.ka8 : soc.ka;
    const int      na  = int8 ? soc.na8 : soc.na;

    const int inflight = ++g_stub_inflight;
    int prev = g_stub_max_inflight.load();
    while (inflight > prev && !g_stub_max_inflight.compare_exchange_weak(prev, inflight)) {}

    // optional delay so concurrent runs really overlap in time
    if (const char * d = getenv("STUB_RUN_DELAY_MS")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(atoi(d)));
    }

    // decode both operands once, B straight out of the native layout, so a real model runs
    // through the stub in seconds instead of minutes (end-to-end tests)
    auto val = [&](const uint8_t * p, size_t i) {
        return int8 ? (float) ((const int8_t *) p)[i] : fp16_to_fp32(((const uint16_t *) p)[i]);
    };
    std::vector<float> a((size_t) M * K), bt((size_t) N * K);
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = val(A, i);
    }
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            bt[(size_t) n * K + k] = val(B, native_index(k, n, K, ka, na));
        }
    }
    for (int m = 0; m < M; m++) {
        const float * am = a.data() + (size_t) m * K;
        for (int n = 0; n < N; n++) {
            const float * bn = bt.data() + (size_t) n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                acc += am[k] * bn[k];
            }
            if (int8) {
                ((int32_t *) C)[(size_t) m * N + n] = (int32_t) acc; // exact, the products are small integers
            } else {
                ((float *) C)[(size_t) m * N + n] = acc;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_stub_mutex);
        stub_write_back(Cm->block, Cm->offset, (size_t) M * N * 4);
    }
    g_stub_inflight--;
    g_stub_runs++;
    if (M > 1) {
        g_stub_work_runs++;
    }
    if (int8) {
        g_stub_int8_runs++;
    }
    g_stub_core_mask |= (int) core;
    return RKNN_SUCC;
}

int rknn_matmul_destroy(rknn_matmul_ctx ctx) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    g_ctxs.erase(ctx);
    return RKNN_SUCC;
}

int rknn_B_normal_layout_to_native_layout(void * B_input, void * B_output, int K, int N, rknn_matmul_info * info) {
    const stub_soc soc = stub_get_soc();

    const bool int8 = stub_is_int8(info);
    const int  ka   = int8 ? soc.ka8 : soc.ka;
    const int  na   = int8 ? soc.na8 : soc.na;
    if (info->K != K || info->N != N) return RKNN_ERR_PARAM_INVALID;
    if (K % ka != 0 || N % na != 0) return RKNN_ERR_PARAM_INVALID;

    // real hardware would write a segmented layout here and the matmul would be silently wrong
    if (soc.ksplit > 0 && K > soc.ksplit) {
        fprintf(stderr, "stub: B conversion with K=%d above the %s split threshold %d\n", K, soc.name, soc.ksplit);
        abort();
    }

    const size_t es = int8 ? 1 : 2;
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            memcpy((uint8_t *) B_output + native_index(k, n, K, ka, na) * es, (const uint8_t *) B_input + ((size_t) k * N + n) * es, es);
        }
    }
    return RKNN_SUCC;
}

static rknn_tensor_mem * stub_new_mem(stub_block * blk, size_t offset, size_t size) {
    rknn_tensor_mem * mem = (rknn_tensor_mem *) calloc(1, sizeof(rknn_tensor_mem));
    mem->virt_addr = blk->host.data() + offset;
    mem->size      = (uint32_t) size;
    mem->offset    = (int32_t) offset;
    mem->fd        = blk->fd;
    blk->refs++;
    g_mems[mem] = new stub_mem{ blk, offset, size };
    return mem;
}

rknn_tensor_mem * rknn_create_mem(rknn_context, uint32_t size) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);

    // fault injection: the next allocation fails, once
    if (const char * f = getenv("STUB_FAIL_NEXT_MEM")) {
        if (atoi(f) != 0) {
            setenv("STUB_FAIL_NEXT_MEM", "0", 1);
            return nullptr;
        }
    }

    // new memory holds junk, so a CPU write of zeros is a change the cache must write back
    stub_block * blk = new stub_block;
    blk->host.assign(size, 0xa5);
    blk->clean.assign(size, 0xa5);
    blk->device.assign(size, 0xa5);
    blk->fd = g_next_fd++;
    g_fds[blk->fd] = blk;
    return stub_new_mem(blk, 0, size);
}

rknn_tensor_mem * rknn_create_mem_from_fd(rknn_context, int32_t fd, void * virt, uint32_t size, int32_t offset) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_fds.find(fd);
    if (it == g_fds.end() || offset < 0 || virt != it->second->host.data() || (size_t) offset + size > it->second->host.size()) {
        return nullptr;
    }
    return stub_new_mem(it->second, (size_t) offset, size);
}

int rknn_mem_sync(rknn_context, rknn_tensor_mem * mem, rknn_mem_sync_mode mode) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_mems.find(mem);
    if (it == g_mems.end()) return RKNN_ERR_PARAM_INVALID;
    stub_block * b   = it->second->block;
    const size_t off = it->second->offset;
    const size_t n   = it->second->size;
    if (mode & RKNN_MEMORY_SYNC_TO_DEVICE) {
        memcpy(b->device.data() + off, b->host.data() + off, n);
        memcpy(b->clean.data() + off, b->host.data() + off, n);
    }
    if (mode & RKNN_MEMORY_SYNC_FROM_DEVICE) {
        stub_write_back(b, off, n);
        memcpy(b->host.data() + off, b->device.data() + off, n);
        memcpy(b->clean.data() + off, b->device.data() + off, n);
    }
    return RKNN_SUCC;
}

int rknn_destroy_mem(rknn_context, rknn_tensor_mem * mem) {
    std::lock_guard<std::mutex> lock(g_stub_mutex);
    auto it = g_mems.find(mem);
    if (it != g_mems.end()) {
        stub_block * b = it->second->block;
        if (--b->refs == 0) {
            g_fds.erase(b->fd);
            delete b;
        }
        delete it->second;
        g_mems.erase(it);
    }
    free(mem);
    return RKNN_SUCC;
}

int rknn_query(rknn_context, rknn_query_cmd cmd, void * info, uint32_t size) {
    if (cmd == RKNN_QUERY_SDK_VERSION && size >= sizeof(rknn_sdk_version)) {
        rknn_sdk_version * v = (rknn_sdk_version *) info;
        strcpy(v->api_version, "2.3.0 (stub)");
        strcpy(v->drv_version, "0.9.8 (stub)");
        return RKNN_SUCC;
    }
    return RKNN_ERR_PARAM_INVALID;
}

} // extern "C"
