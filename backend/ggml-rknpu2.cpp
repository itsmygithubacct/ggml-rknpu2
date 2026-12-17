// RKNPU2 backend for Rockchip NPUs (RK3588, RK3576, RK3566/RK3568, RK3562)
//
// Offloads large matrix multiplications with static weights to the NPU through the
// rknn matmul API in librknnrt.so. Everything else stays on the CPU backend, the
// scheduler splits the graph for us. Same shape as the BLAS backend.
//
// The NPU computes C(M,N) = A(M,K) x B(K,N) in fp16 with fp32 accumulate.
// ggml mul_mat maps as: A = src1 (activations), B = src0 transposed (weights), C = dst.
// Weights are transposed, converted to the chip native layout once and kept in NPU
// memory. Quantized weights are dequantized to fp16 on the way in.
//
// The NPU has hard shape limits (K and N alignment, K max) that differ per chip, so
// supports_op only claims what the chip can do. Anything the runtime still rejects at
// setup time is remembered and never offered again, and a matmul that fails mid-flight
// falls back to a plain CPU loop, so a wrong guess costs speed but never correctness.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-rknpu2.h"
#include "ggml-backend-impl.h"

#include "rknn_api.h"
#include "rknn_matmul_api.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

// NPU limits per chip. K/N alignment is in elements and comes from the B native layout
// in rknn_matmul_api.h: fp16 B is (N/n_align, K/k_align, n_align, k_align).
//
// k_max is the largest K we ever hand to one rknn_matmul context/conversion call. The
// API's hard create()/set_io_mem() limit is K<=10240 on every chip, but
// rknn_B_normal_layout_to_native_layout silently switches to a segmented "T native
// layout" once K exceeds a smaller, chip-specific threshold (documented in
// rknn_matmul_api.h): 8192 on RK3588, 4096 on RK3576. A context built for a flat
// native buffer does not know about that segmented layout, so a chunk landing between
// the threshold and 10240 would convert to the wrong buffer shape and silently produce
// wrong matmul results. k_max is capped at that threshold (not just the 10240 create()
// limit) so plan_chunks() never emits a chunk that can trigger it. RK3566/3568/RK3562
// have no documented split threshold, so they keep the plain 10240 cap.
//
// k_chunk is where a longer K gets slower per element, measured on RK3588: a 6144 x 2048
// fp16 weight takes 11.4 ms per 64 rows in one piece and 3.3 ms in three pieces of 2048. It
// is not measured on the other chips, so they keep splitting only where they have to.
//
// n_cores is the number of NPU cores. The header says the matmul core mask is RK3588 only,
// so probe() tests pinning on the real chip and falls back to parallel unpinned contexts.
struct ggml_rknpu2_soc {
    const char * name;
    int64_t      k_align;
    int64_t      n_align;
    int64_t      k_max;
    int          n_cores;
    int64_t      k_align_i8;
    int64_t      n_align_i8;
    int64_t      k_chunk; // longest K that still runs at full speed
    int64_t      m_min;   // smallest batch worth sending to the NPU
};

static const ggml_rknpu2_soc ggml_rknpu2_socs[] = {
    { "rk3588", 32, 16, 8192,  3, 32, 32, 2048,  32  },
    { "rk3576", 32, 16, 4096,  2, 32, 32, 4096,  128 },
    { "rk3566", 16,  8, 10240, 1, 32, 16, 10240, 128 },
    { "rk3568", 16,  8, 10240, 1, 32, 16, 10240, 128 },
    { "rk3562", 32,  8, 10240, 1, 32, 16, 10240, 128 },
};

// conservative default: the strictest alignment and the strictest known B-layout
// split threshold of any supported chip, in case an undetected chip has one too
static const ggml_rknpu2_soc ggml_rknpu2_soc_unknown = { "unknown", 32, 16, 4096, 1, 32, 32, 4096, 128 };

static ggml_rknpu2_soc ggml_rknpu2_detect_soc(void) {
    std::string id;

    if (const char * env = getenv("GGML_RKNPU2_SOC")) {
        id = env;
    } else {
        // the compatible property holds NUL separated strings like "rockchip,rk3588"
        const char * paths[] = { "/proc/device-tree/compatible", "/sys/firmware/devicetree/base/compatible" };
        for (const char * path : paths) {
            FILE * f = fopen(path, "rb");
            if (f == nullptr) {
                continue;
            }
            char   buf[512];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            fclose(f);
            for (size_t i = 0; i < n; i++) {
                if (buf[i] == '\0') {
                    buf[i] = ' ';
                }
            }
            buf[n] = '\0';
            id = buf;
            break;
        }
    }

    for (char & c : id) {
        c = (char) tolower((unsigned char) c);
    }

    for (const ggml_rknpu2_soc & soc : ggml_rknpu2_socs) {
        if (id.find(soc.name) != std::string::npos) {
            return soc;
        }
    }

    return ggml_rknpu2_soc_unknown;
}

static int64_t ggml_rknpu2_env_i64(const char * name, int64_t def) {
    const char * env = getenv(name);
    if (env == nullptr) {
        return def;
    }
    char *  end = nullptr;
    int64_t v   = strtoll(env, &end, 10);
    return (end != env && v > 0) ? v : def;
}

// Default cap for the NPU weight copy, in MB. Every context uses iommu_domain_id 0, which
// the API header limits to 4 GB, so it never goes above 3 GB. The copy is fp16, about 3.5x
// a 4-bit model file, and it comes on top of the model and the KV cache in the same RAM,
// so boards with less memory get at most half of it (1.9 GB on a 4 GB board, not 3 GB).
static int64_t ggml_rknpu2_default_mem_mb(void) {
    const int64_t cap = 3072;

    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return cap;
    }
    long long total_kb = 0;
    char      line[128];
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemTotal: %lld kB", &total_kb) == 1) {
            break;
        }
    }
    fclose(f);

    if (total_kb <= 0) {
        return cap;
    }
    const int64_t half_mb = (int64_t) (total_kb / 1024 / 2);
    return std::max<int64_t>(256, std::min(cap, half_mb));
}

// the two ways the NPU can compute one weight
enum ggml_rknpu2_prec {
    GGML_RKNPU2_FP16 = 0, // fp16 x fp16 -> fp32, the precise one
    GGML_RKNPU2_INT8 = 1, // int8 x int8 -> int32, about twice as fast and half the memory
};

// a matmul context for one (K chunk, N slice) on one core. It is built for a list of batch
// sizes, so a short prompt runs at its own size instead of being padded to the largest one.
struct ggml_rknpu2_kernel {
    rknn_matmul_ctx                  ctx = 0;
    rknn_matmul_info                 info;
    std::vector<rknn_matmul_shape>   shapes;  // ascending M
    std::vector<rknn_matmul_io_attr> attrs;   // one per shape
    bool                             dynamic  = false;
    int                              cur      = -1; // shape in use, index into shapes
    rknn_tensor_mem *                A        = nullptr; // shared, owned by the state
    rknn_tensor_mem *                C        = nullptr; // shared, owned by the state
    rknn_tensor_mem *                bound_B  = nullptr;
};

// NPU resident native layout copy of one weight. All pieces live in one allocation: every
// rknn allocation costs a file descriptor, and one per piece runs a large model into the
// usual limit of 1024 open files.
struct ggml_rknpu2_weight {
    rknn_tensor_mem *                           block = nullptr;
    std::vector<std::vector<rknn_tensor_mem *>> B;     // views into block, [column slice][K chunk]
    std::vector<std::vector<float>>             scale; // int8 only, [K chunk][output column]
    uint64_t                                    fingerprint = 0;
    size_t                                      bytes = 0;
};

// one column range of the output, run on its own NPU core
struct ggml_rknpu2_slice {
    int64_t n0;
    int64_t nc;
    int     core;
};

// how one weight is cut up for the NPU
struct ggml_rknpu2_plan {
    ggml_rknpu2_prec               prec = GGML_RKNPU2_FP16;
    std::vector<int64_t>           chunks; // along K, the results are added up
    std::vector<ggml_rknpu2_slice> slices; // along N, the results sit side by side
};

// where the time goes, printed when the backend is freed if GGML_RKNPU2_STATS is set
struct ggml_rknpu2_stats {
    int64_t n_matmul  = 0;
    int64_t n_jobs    = 0;
    int64_t us_total  = 0;
    int64_t us_input  = 0; // activations to fp16/int8
    int64_t us_bind   = 0; // attaching weights, summed over cores
    int64_t us_run    = 0; // NPU busy, summed over cores
    int64_t us_output = 0; // results back to float, summed over cores
    int64_t n_weights = 0;
    int64_t us_upload = 0; // one time weight conversion
};

// Workers for the extra NPU cores. Started once: a matmul runs for a few ms, so creating a
// thread per call costs a large part of what the extra core wins.
struct ggml_rknpu2_workers {
    std::vector<std::thread> threads;

    std::mutex              mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;

    std::function<void(size_t)> fn;
    uint64_t                    gen      = 0;
    size_t                      n_active = 0;
    size_t                      pending  = 0;
    bool                        stop     = false;

    ~ggml_rknpu2_workers() { shutdown(); }

    void start(size_t n) {
        // gen survives a shutdown, new workers must not take an old job as new work
        uint64_t cur;
        {
            std::lock_guard<std::mutex> lock(mutex);
            cur = gen;
        }
        for (size_t i = 0; i < n; i++) {
            threads.emplace_back([this, i, cur] { loop(i, cur); });
        }
    }

    void loop(size_t idx, uint64_t seen) {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            cv_work.wait(lock, [&] { return stop || gen != seen; });
            if (stop) {
                return;
            }
            seen = gen;
            if (idx >= n_active) {
                continue;
            }
            std::function<void(size_t)> job = fn;
            lock.unlock();

            job(idx + 1);

            lock.lock();
            if (--pending == 0) {
                cv_done.notify_one();
            }
        }
    }

    // run job(0) here and job(1..n) on the workers, return when all are done
    void run(size_t n, const std::function<void(size_t)> & job) {
        if (n > threads.size()) {
            n = threads.size();
        }
        if (n > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            fn       = job;
            n_active = n;
            pending  = n;
            gen++;
            cv_work.notify_all();
        }

        job(0);

        if (n > 0) {
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock, [&] { return pending == 0; });
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            gen++;
        }
        cv_work.notify_all();
        for (std::thread & t : threads) {
            t.join();
        }
        threads.clear();
        stop     = false;
        fn       = nullptr;
        n_active = 0;
        pending  = 0;
    }
};

struct ggml_rknpu2_weight_key {
    const void * data;
    int64_t      k;
    int64_t      n;
    ggml_type    type;

    bool operator<(const ggml_rknpu2_weight_key & o) const {
        return std::tie(data, k, n, type) < std::tie(o.data, o.k, o.n, o.type);
    }
};

// (precision, K chunk number, K chunk size, N slice size, core). The core is part of the key
// because a context carries its own core mask. The chunk number is there because each chunk
// has its own input buffer, which then stays attached to the context.
typedef std::tuple<int, int, int64_t, int64_t, int> ggml_rknpu2_shape;

// one NPU allocation and views of its first n bytes. The runtime flushes the CPU cache for
// the whole size of a buffer, so a short prompt must not use the handle of the full one.
struct ggml_rknpu2_buffer {
    rknn_tensor_mem *                    block = nullptr;
    std::map<size_t, rknn_tensor_mem *>  views;
};

struct ggml_rknpu2_state {
    std::mutex mutex;

    ggml_rknpu2_soc soc = ggml_rknpu2_soc_unknown;

    rknn_matmul_ctx root = 0; // small context that owns every NPU allocation

    std::map<ggml_rknpu2_shape, ggml_rknpu2_kernel>      kernels;
    std::map<ggml_rknpu2_weight_key, ggml_rknpu2_weight> weights;
    std::set<ggml_rknpu2_shape>                          rejected;         // shapes the runtime refused
    std::set<ggml_rknpu2_weight_key>                     rejected_weights; // weights we could not put on the NPU
    std::map<ggml_rknpu2_weight_key, size_t>             reserved;         // accepted by supports_op, not uploaded yet
    std::map<std::pair<int, size_t>, ggml_rknpu2_buffer> inputs;           // [K chunk number, bytes]
    std::map<std::pair<int, size_t>, ggml_rknpu2_buffer> outputs;          // [core, bytes]

    size_t bytes_used     = 0;
    size_t bytes_reserved = 0;
    size_t bytes_cap      = 0; // 0 means only limited by allocation failures

    ggml_rknpu2_workers workers;

    std::vector<int64_t> batches;       // batch sizes each context is built for, ascending
    int64_t m_min       = 0;
    int64_t m_max       = 0;
    int64_t k_chunk     = 0;            // largest K handed to one matmul
    int     n_cores     = 1;
    int     n_threads   = 1;            // CPU threads for conversions, at least one per core
    bool    pin_cores   = false;        // each slice context is pinned to its core, else the driver picks a free core
    bool    f32_weights = false;
    bool    int8        = false;        // compute quantized weights in int8 instead of fp16

    std::vector<float>       row_scale; // [K chunk][row] of the batch being computed
    bool                     print_stats = false;
    ggml_rknpu2_stats        stats;

    int n_backends   = 0;
    int availability = -1; // -1 unknown, 0 no NPU, 1 ok
    bool warned_fallback = false;
    bool warned_f32      = false;
    bool announced       = false; // said once that the NPU is doing work
};

static ggml_rknpu2_state & ggml_rknpu2_get_state(void) {
    static ggml_rknpu2_state state;
    return state;
}

static rknn_core_mask ggml_rknpu2_core_mask(int core) {
    switch (core) {
        case 0:  return RKNN_NPU_CORE_0;
        case 1:  return RKNN_NPU_CORE_1;
        case 2:  return RKNN_NPU_CORE_2;
        default: return RKNN_NPU_CORE_AUTO;
    }
}

static size_t ggml_rknpu2_elem_size(ggml_rknpu2_prec prec) {
    return prec == GGML_RKNPU2_INT8 ? 1 : 2;
}

static int64_t ggml_rknpu2_k_align(const ggml_rknpu2_soc & soc, ggml_rknpu2_prec prec) {
    return prec == GGML_RKNPU2_INT8 ? soc.k_align_i8 : soc.k_align;
}

static int64_t ggml_rknpu2_n_align(const ggml_rknpu2_soc & soc, ggml_rknpu2_prec prec) {
    return prec == GGML_RKNPU2_INT8 ? soc.n_align_i8 : soc.n_align;
}

static rknn_matmul_info ggml_rknpu2_matmul_info(ggml_rknpu2_prec prec, int64_t M, int64_t K, int64_t N) {
    rknn_matmul_info info;
    memset(&info, 0, sizeof(info));
    info.M         = (int32_t) M;
    info.K         = (int32_t) K;
    info.N         = (int32_t) N;
    info.type      = prec == GGML_RKNPU2_INT8 ? RKNN_INT8_MM_INT8_TO_INT32 : RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
    info.B_layout  = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = RKNN_MM_LAYOUT_NORM;
    return info;
}

// Split the output columns over the NPU cores. Each core gets its own slice of B, so total
// weight traffic is unchanged and no reduction is needed. Very wide outputs (a 250k token
// vocabulary) get several slices per core, which keeps the result buffers small.
static void ggml_rknpu2_plan_slices(int64_t N, int64_t n_align, int n_cores, std::vector<ggml_rknpu2_slice> & slices) {
    const int64_t n_cap = 8192;
    const int64_t units = N / n_align;

    int64_t parts = n_cores > 1 && units >= n_cores ? n_cores : 1;
    const bool split = parts > 1;
    parts *= (N + parts * n_cap - 1) / (parts * n_cap);

    slices.clear();
    int64_t u0 = 0;
    for (int64_t i = 0; i < parts; i++) {
        const int64_t u1 = units * (i + 1) / parts;
        slices.push_back({ u0 * n_align, (u1 - u0) * n_align, split ? (int) (i % n_cores) : -1 });
        u0 = u1;
    }
}

// split K so every chunk is aligned and at most k_chunk long
static bool ggml_rknpu2_plan_chunks(int64_t K, int64_t k_align, int64_t k_chunk, std::vector<int64_t> & chunks) {
    chunks.clear();

    if (K <= 0 || K % k_align != 0) {
        return false;
    }

    const int64_t n    = (K + k_chunk - 1) / k_chunk;
    const int64_t size = ((K + n - 1) / n + k_align - 1) / k_align * k_align;

    for (int64_t left = K; left > 0; left -= size) {
        chunks.push_back(std::min(left, size));
    }
    return true;
}

// how to run a K x N weight of this type, false if the NPU cannot
static bool ggml_rknpu2_make_plan(const ggml_rknpu2_state & state, ggml_type type, int64_t K, int64_t N, ggml_rknpu2_plan & plan) {
    const ggml_rknpu2_prec tries[] = { GGML_RKNPU2_INT8, GGML_RKNPU2_FP16 };
    for (ggml_rknpu2_prec prec : tries) {
        // full precision weights were kept that way for a reason, only quantized ones go to int8
        if (prec == GGML_RKNPU2_INT8 && (!state.int8 || !ggml_is_quantized(type))) {
            continue;
        }
        const int64_t k_align = ggml_rknpu2_k_align(state.soc, prec);
        const int64_t n_align = ggml_rknpu2_n_align(state.soc, prec);
        if (N < n_align || N % n_align != 0 || !ggml_rknpu2_plan_chunks(K, k_align, state.k_chunk / k_align * k_align, plan.chunks)) {
            continue;
        }
        plan.prec = prec;
        ggml_rknpu2_plan_slices(N, n_align, state.n_cores, plan.slices);
        return true;
    }
    return false;
}

// cheap content sample, guards against a freed weight pointer being reused by a new tensor
static uint64_t ggml_rknpu2_fingerprint(const ggml_tensor * t) {
    const uint8_t * p = (const uint8_t *) t->data;
    const size_t    n = ggml_nbytes(t);

    uint64_t h = 1469598103934665603ull ^ (uint64_t) n;
    for (int i = 0; i < 8; i++) {
        const size_t off = (size_t) ((double) i / 8.0 * (double) (n > 8 ? n - 8 : 0));
        uint64_t     v   = 0;
        memcpy(&v, p + off, n >= off + 8 ? 8 : (n - off));
        h = (h ^ v) * 1099511628211ull;
    }
    return h;
}

// number conversions. ggml-base has portable versions of some of these, but they are scalar
// and would take longer than the matmul itself.

static float ggml_rknpu2_absmax(const float * x, int64_t n) {
    float   r = 0.0f;
    int64_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t m0 = vdupq_n_f32(0.0f);
    float32x4_t m1 = m0;
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    r = vmaxvq_f32(vmaxq_f32(m0, m1));
#endif
    for (; i < n; i++) {
        // not fmaxf, which drops NaN: a NaN in the input must show up in the result
        const float a = fabsf(x[i]);
        r = a > r || a != a ? a : r;
    }
    return r;
}

static void ggml_rknpu2_to_fp16(const float * x, ggml_fp16_t * y, int64_t n, float s) {
    int64_t i = 0;
#if defined(__ARM_NEON) && !defined(_MSC_VER)
    for (; i + 8 <= n; i += 8) {
        const float16x4_t a = vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x + i), s));
        const float16x4_t b = vcvt_f16_f32(vmulq_n_f32(vld1q_f32(x + i + 4), s));
        vst1q_u16((uint16_t *) y + i, vcombine_u16(vreinterpret_u16_f16(a), vreinterpret_u16_f16(b)));
    }
#endif
    for (; i < n; i++) {
        y[i] = ggml_fp32_to_fp16(x[i] * s);
    }
}

static void ggml_rknpu2_to_int8(const float * x, int8_t * y, int64_t n, float s) {
    int64_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        const int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i),      s));
        const int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4),  s));
        const int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 8),  s));
        const int32x4_t d = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 12), s));
        vst1q_s8(y + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))),
                                    vqmovn_s16(vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)))));
    }
#endif
    for (; i < n; i++) {
        y[i] = (int8_t) std::max(-127.0f, std::min(127.0f, nearbyintf(x[i] * s)));
    }
}

// d = c * s, or d += c * s for every K chunk after the first
static void ggml_rknpu2_store_fp32(float * d, const float * c, int64_t n, float s, bool add) {
    if (!add && s == 1.0f) {
        memcpy(d, c, (size_t) n * sizeof(float));
    } else if (!add) {
        for (int64_t i = 0; i < n; i++) {
            d[i] = c[i] * s;
        }
    } else {
        for (int64_t i = 0; i < n; i++) {
            d[i] += c[i] * s;
        }
    }
}

static void ggml_rknpu2_store_int32(float * d, const int32_t * c, const float * col_scale, int64_t n, float s, bool add) {
    if (!add) {
        for (int64_t i = 0; i < n; i++) {
            d[i] = (float) c[i] * (col_scale[i] * s);
        }
    } else {
        for (int64_t i = 0; i < n; i++) {
            d[i] += (float) c[i] * (col_scale[i] * s);
        }
    }
}

// The native layout of B is (N/n_align, K/k_align, n_align, k_align): k_align values of one
// output column in a row, then the same for the next column. A ggml weight row is one output
// column, so a row only has to be dealt out in runs of k_align. This replaces a transpose
// plus rknn_B_normal_layout_to_native_layout, which took most of the load time.
static void ggml_rknpu2_put_column(uint8_t * B, const void * col, int64_t n, int64_t K, int64_t k_align, int64_t n_align, size_t es) {
    uint8_t * p = B + (size_t) (n / n_align * n_align * K + n % n_align * k_align) * es;
    for (int64_t k = 0; k < K; k += k_align) {
        memcpy(p + (size_t) (k * n_align) * es, (const uint8_t *) col + (size_t) k * es, (size_t) k_align * es);
    }
}

// compare that against the runtime's own converter, in case a runtime or chip differs
static bool ggml_rknpu2_layout_known(const ggml_rknpu2_soc & soc, ggml_rknpu2_prec prec) {
    const int64_t ka = ggml_rknpu2_k_align(soc, prec);
    const int64_t na = ggml_rknpu2_n_align(soc, prec);
    const int64_t K  = ka * 3;
    const int64_t N  = na * 2;
    const size_t  es = ggml_rknpu2_elem_size(prec);

    std::vector<uint8_t> norm((size_t) (K * N) * es), want(norm.size()), got(norm.size()), col((size_t) K * es);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t k = 0; k < K; k++) {
            const int         v  = (int) ((n * 31 + k * 7) % 251) - 125;
            const int8_t      v8 = (int8_t) v;
            const ggml_fp16_t vf = ggml_fp32_to_fp16((float) v);
            const void *      p  = prec == GGML_RKNPU2_INT8 ? (const void *) &v8 : (const void *) &vf;
            memcpy(col.data()  + (size_t) k * es, p, es);
            memcpy(norm.data() + (size_t) (k * N + n) * es, p, es);
        }
        ggml_rknpu2_put_column(got.data(), col.data(), n, K, ka, na, es);
    }

    rknn_matmul_info info = ggml_rknpu2_matmul_info(prec, 1, K, N);
    return rknn_B_normal_layout_to_native_layout(norm.data(), want.data(), (int) K, (int) N, &info) == RKNN_SUCC && want == got;
}

// Run one small matmul pinned to one core and check the result. True only if the runtime
// accepts the mask and the core computes correctly. Also used for int8, unpinned.
static bool ggml_rknpu2_core_works(const ggml_rknpu2_soc & soc, ggml_rknpu2_prec prec, rknn_core_mask mask) {
    const int64_t K  = ggml_rknpu2_k_align(soc, prec);
    const int64_t N  = ggml_rknpu2_n_align(soc, prec);
    const size_t  es = ggml_rknpu2_elem_size(prec);

    rknn_matmul_ctx     ctx;
    rknn_matmul_info    info = ggml_rknpu2_matmul_info(prec, 1, K, N);
    rknn_matmul_io_attr io_attr;

    if (rknn_matmul_create(&ctx, &info, &io_attr) != RKNN_SUCC) {
        return false;
    }

    bool ok = (mask == RKNN_NPU_CORE_AUTO || rknn_matmul_set_core_mask(ctx, mask) == RKNN_SUCC) &&
              io_attr.A.size == (uint32_t) (K * es) && io_attr.B.size == (uint32_t) (K * N * es) && io_attr.C.size == (uint32_t) (N * 4);

    rknn_tensor_mem * A = ok ? rknn_create_mem(ctx, io_attr.A.size) : nullptr;
    rknn_tensor_mem * B = ok ? rknn_create_mem(ctx, io_attr.B.size) : nullptr;
    rknn_tensor_mem * C = ok ? rknn_create_mem(ctx, io_attr.C.size) : nullptr;
    ok = ok && A && B && C;

    if (ok) {
        // A is all 1 and column n of B is n%8+1, so C[n] = K*(n%8+1), exact in every type
        std::vector<uint8_t> col((size_t) K * es);
        for (int64_t n = 0; n < N; n++) {
            for (int64_t k = 0; k < K; k++) {
                if (prec == GGML_RKNPU2_INT8) {
                    ((int8_t *) col.data())[k] = (int8_t) (n % 8 + 1);
                } else {
                    ((ggml_fp16_t *) col.data())[k] = ggml_fp32_to_fp16((float) (n % 8 + 1));
                }
            }
            ggml_rknpu2_put_column((uint8_t *) B->virt_addr, col.data(), n, K, K, N, es);
        }
        for (int64_t k = 0; k < K; k++) {
            if (prec == GGML_RKNPU2_INT8) {
                ((int8_t *) A->virt_addr)[k] = 1;
            } else {
                ((ggml_fp16_t *) A->virt_addr)[k] = ggml_fp32_to_fp16(1.0f);
            }
        }
        memset(C->virt_addr, 0, io_attr.C.size);

        // C is synced to the device too. The zeros just written sit in the CPU cache, and
        // without this they can be written back over the result the NPU puts in memory.
        ok = rknn_matmul_set_io_mem(ctx, A, &io_attr.A) == RKNN_SUCC &&
             rknn_matmul_set_io_mem(ctx, B, &io_attr.B) == RKNN_SUCC &&
             rknn_matmul_set_io_mem(ctx, C, &io_attr.C) == RKNN_SUCC &&
             rknn_mem_sync(ctx, A, RKNN_MEMORY_SYNC_TO_DEVICE) == RKNN_SUCC &&
             rknn_mem_sync(ctx, B, RKNN_MEMORY_SYNC_TO_DEVICE) == RKNN_SUCC &&
             rknn_mem_sync(ctx, C, RKNN_MEMORY_SYNC_TO_DEVICE) == RKNN_SUCC &&
             rknn_matmul_run(ctx) == RKNN_SUCC &&
             rknn_mem_sync(ctx, C, RKNN_MEMORY_SYNC_FROM_DEVICE) == RKNN_SUCC;

        for (int64_t n = 0; ok && n < N; n++) {
            const int64_t want = K * (n % 8 + 1);
            ok = prec == GGML_RKNPU2_INT8 ? ((const int32_t *) C->virt_addr)[n] == want : ((const float *) C->virt_addr)[n] == (float) want;
        }
    }

    if (A) rknn_destroy_mem(ctx, A);
    if (B) rknn_destroy_mem(ctx, B);
    if (C) rknn_destroy_mem(ctx, C);
    rknn_matmul_destroy(ctx);
    return ok;
}

// The batch sizes a context is built for. The NPU takes about as long for 33 rows as for 64
// in fp16, int8 gains from steps of 32, and the gain from fine steps shrinks for big batches.
static std::vector<int64_t> ggml_rknpu2_batch_sizes(int64_t m_max) {
    std::vector<int64_t> r;
    for (int64_t m = 32; m < m_max; m += m < 256 ? 32 : m < 1024 ? 64 : 256) {
        r.push_back(m);
    }
    r.push_back(m_max);
    return r;
}

static void ggml_rknpu2_probe(ggml_rknpu2_state & state) {
    if (state.availability != -1) {
        return;
    }

    // a plain way to compare against the CPU alone, or to rule the NPU out when debugging
    const char * off = getenv("GGML_RKNPU2_DISABLE");
    if (off != nullptr && *off != '\0' && strcmp(off, "0") != 0) {
        GGML_LOG_INFO("%s: NPU turned off by GGML_RKNPU2_DISABLE, everything runs on the CPU\n", __func__);
        state.availability = 0;
        return;
    }

    state.soc         = ggml_rknpu2_detect_soc();
    state.m_min       = ggml_rknpu2_env_i64("GGML_RKNPU2_MIN_M", state.soc.m_min);
    state.m_max       = ggml_rknpu2_env_i64("GGML_RKNPU2_MAX_M", 512);
    state.k_chunk     = std::min(ggml_rknpu2_env_i64("GGML_RKNPU2_CHUNK_K", state.soc.k_chunk), state.soc.k_max);
    // stop below the iommu domain limit and the board's RAM, so a model too big for the NPU
    // leaves its remaining tensors on the CPU backend instead of allocating until
    // rknn_create_mem fails or the board runs out of memory. More domains would raise it.
    state.bytes_cap   = (size_t) ggml_rknpu2_env_i64("GGML_RKNPU2_MEM_MB", ggml_rknpu2_default_mem_mb()) * 1024 * 1024;
    state.f32_weights = getenv("GGML_RKNPU2_F32_WEIGHTS") != nullptr;
    state.print_stats = getenv("GGML_RKNPU2_STATS") != nullptr;
    state.n_cores     = (int) ggml_rknpu2_env_i64("GGML_RKNPU2_CORES", state.soc.n_cores);


    if (state.n_cores > state.soc.n_cores) state.n_cores = state.soc.n_cores;
    if (state.k_chunk < 64) state.k_chunk = 64;

    if (state.m_max < state.m_min) {
        state.m_max = state.m_min;
    }
    state.batches = ggml_rknpu2_batch_sizes(state.m_max);

    rknn_matmul_info    info = ggml_rknpu2_matmul_info(GGML_RKNPU2_FP16, 1, state.soc.k_align, state.soc.n_align);
    rknn_matmul_io_attr io_attr;

    if (rknn_matmul_create(&state.root, &info, &io_attr) != RKNN_SUCC) {
        GGML_LOG_INFO("%s: no usable Rockchip NPU found, backend disabled\n", __func__);
        state.root         = 0;
        state.availability = 0;
        return;
    }

    rknn_sdk_version ver;
    memset(&ver, 0, sizeof(ver));
    if (rknn_query(state.root, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) == RKNN_SUCC) {
        GGML_LOG_INFO("%s: rknn api %s, driver %s\n", __func__, ver.api_version, ver.drv_version);
    }

    if (!ggml_rknpu2_layout_known(state.soc, GGML_RKNPU2_FP16)) {
        GGML_LOG_WARN("%s: this NPU runtime stores weights in an unknown layout, backend disabled\n", __func__);
        rknn_matmul_destroy(state.root);
        state.root         = 0;
        state.availability = 0;
        return;
    }

    state.int8 = false;
    const char * prec = getenv("GGML_RKNPU2_PRECISION");
    if (prec != nullptr && strcmp(prec, "int8") == 0) {
        state.int8 = ggml_rknpu2_layout_known(state.soc, GGML_RKNPU2_INT8) &&
                     ggml_rknpu2_core_works(state.soc, GGML_RKNPU2_INT8, RKNN_NPU_CORE_AUTO);
        if (!state.int8) {
            GGML_LOG_WARN("%s: int8 does not work on this NPU, using fp16\n", __func__);
        }
    } else if (prec != nullptr && strcmp(prec, "fp16") != 0) {
        GGML_LOG_WARN("%s: GGML_RKNPU2_PRECISION=%s is not fp16 or int8, using fp16\n", __func__, prec);
    }

    // pin each slice to its own core if the runtime really supports it on this chip.
    // Otherwise the slices still run in parallel and the driver puts each job on a free core.
    state.pin_cores = false;
    if (state.n_cores > 1) {
        state.pin_cores = true;
        for (int i = 0; i < state.n_cores && state.pin_cores; i++) {
            state.pin_cores = ggml_rknpu2_core_works(state.soc, GGML_RKNPU2_FP16, ggml_rknpu2_core_mask(i));
        }
        if (!state.pin_cores) {
            GGML_LOG_INFO("%s: runtime does not accept a core mask on %s, running %d contexts in parallel without pinning\n",
                          __func__, state.soc.name, state.n_cores);
        }
    }

    // converting weights is CPU work, use the fast cores of the chip for it (4 on every one)
    state.n_threads = std::max(state.n_cores, std::min(4, (int) std::thread::hardware_concurrency()));
    state.workers.start((size_t) state.n_threads - 1);

    GGML_LOG_INFO("%s: SoC %s, %s, K align %d, N align %d, K chunk %d, batches %d to %d, cores %d (%s), weight memory cap %zu MB\n", __func__,
                  state.soc.name, state.int8 ? "int8" : "fp16", (int) state.soc.k_align, (int) state.soc.n_align,
                  (int) state.k_chunk, (int) state.m_min, (int) state.m_max, state.n_cores,
                  state.n_cores == 1 ? "single" : state.pin_cores ? "pinned" : "parallel",
                  state.bytes_cap / (1024 * 1024));

    state.availability = 1;
}

// the first `bytes` of a shared buffer, which is created with room for `cap` on first use.
// Caller holds the mutex.
static rknn_tensor_mem * ggml_rknpu2_view(ggml_rknpu2_state & state, std::map<std::pair<int, size_t>, ggml_rknpu2_buffer> & pool,
                                          int id, size_t cap, size_t bytes) {
    ggml_rknpu2_buffer & buf = pool[{ id, cap }];
    if (buf.block == nullptr) {
        buf.block = rknn_create_mem(state.root, (uint32_t) cap);
        if (buf.block == nullptr) {
            return nullptr;
        }
        memset(buf.block->virt_addr, 0, cap);
        rknn_mem_sync(state.root, buf.block, RKNN_MEMORY_SYNC_TO_DEVICE);
        state.bytes_used += cap;
    }
    rknn_tensor_mem *& view = buf.views[bytes];
    if (view == nullptr) {
        view = rknn_create_mem_from_fd(state.root, buf.block->fd, buf.block->virt_addr, (uint32_t) bytes, 0);
    }
    return view;
}

// caller holds the mutex
static ggml_rknpu2_kernel * ggml_rknpu2_get_kernel(ggml_rknpu2_state & state, ggml_rknpu2_prec prec, int chunk, int64_t Kc, int64_t nc, int core) {
    const ggml_rknpu2_shape shape((int) prec, chunk, Kc, nc, core);

    auto it = state.kernels.find(shape);
    if (it != state.kernels.end()) {
        return &it->second;
    }
    if (state.rejected.count(shape)) {
        return nullptr;
    }

    const size_t es = ggml_rknpu2_elem_size(prec);

    ggml_rknpu2_kernel k;
    for (int64_t m : state.batches) {
        k.shapes.push_back({ (int32_t) m, (int32_t) Kc, (int32_t) nc });
    }
    k.attrs.resize(k.shapes.size());
    k.info = ggml_rknpu2_matmul_info(prec, state.m_max, Kc, nc);

    k.dynamic = k.shapes.size() > 1 &&
                rknn_matmul_create_dynamic_shape(&k.ctx, &k.info, (int) k.shapes.size(), k.shapes.data(), k.attrs.data()) == RKNN_SUCC;
    if (!k.dynamic) {
        // one size only, every batch is padded to it
        k.shapes.assign(1, { (int32_t) state.m_max, (int32_t) Kc, (int32_t) nc });
        k.attrs.resize(1);
        if (rknn_matmul_create(&k.ctx, &k.info, k.attrs.data()) != RKNN_SUCC) {
            GGML_LOG_DEBUG("%s: runtime refused K=%d N=%d, keeping it on CPU\n", __func__, (int) Kc, (int) nc);
            state.rejected.insert(shape);
            return nullptr;
        }
    }

    // we index A and C as plain row major and write B ourselves, refuse the shape if the runtime disagrees
    const char * err = nullptr;
    for (size_t i = 0; i < k.shapes.size(); i++) {
        const int64_t m = k.shapes[i].M;
        if (k.attrs[i].A.size != (uint32_t) (m * Kc * es) || k.attrs[i].C.size != (uint32_t) (m * nc * 4) ||
            k.attrs[i].B.size != (uint32_t) (Kc * nc * es)) {
            err = "unexpected A/B/C layout";
        }
    }
    if (err == nullptr && state.pin_cores && core >= 0 && rknn_matmul_set_core_mask(k.ctx, ggml_rknpu2_core_mask(core)) != RKNN_SUCC) {
        err = "core mask refused";
    }
    if (err == nullptr) {
        const size_t cap_a = (size_t) (state.m_max * Kc) * es;
        const size_t cap_c = (size_t) (state.m_max * nc) * 4;
        k.A = ggml_rknpu2_view(state, state.inputs,  chunk, cap_a, cap_a);
        k.C = ggml_rknpu2_view(state, state.outputs, core,  cap_c, cap_c);
        if (k.A == nullptr || k.C == nullptr) {
            err = "out of NPU memory";
        }
    }
    if (err != nullptr) {
        GGML_LOG_WARN("%s: %s for K=%d N=%d, keeping it on CPU\n", __func__, err, (int) Kc, (int) nc);
        rknn_matmul_destroy(k.ctx);
        state.rejected.insert(shape);
        return nullptr;
    }

    auto res = state.kernels.emplace(shape, k);
    return &res.first->second;
}

// Pick the batch size for the next runs. Every buffer has to be attached again after a
// change, a context that keeps an old one hangs the NPU until the driver's 6 s timeout.
// Caller holds the mutex.
static bool ggml_rknpu2_set_batch(ggml_rknpu2_state & state, ggml_rknpu2_prec prec, int chunk, int core, ggml_rknpu2_kernel & k, int64_t rows) {
    int idx = 0;
    while (k.shapes[idx].M < rows) {
        idx++;
    }
    if (idx == k.cur) {
        return true;
    }
    k.cur     = -1;
    k.bound_B = nullptr;

    const size_t        es    = ggml_rknpu2_elem_size(prec);
    const size_t        cap_a = (size_t) state.m_max * k.shapes[idx].K * es;
    const size_t        cap_c = (size_t) state.m_max * k.shapes[idx].N * 4;
    rknn_matmul_io_attr & at  = k.attrs[idx];

    k.A = ggml_rknpu2_view(state, state.inputs,  chunk, cap_a, at.A.size);
    k.C = ggml_rknpu2_view(state, state.outputs, core,  cap_c, at.C.size);
    if (k.A == nullptr || k.C == nullptr ||
        (k.dynamic && rknn_matmul_set_dynamic_shape(k.ctx, &k.shapes[idx]) != RKNN_SUCC) ||
        rknn_matmul_set_io_mem(k.ctx, k.A, &at.A) != RKNN_SUCC ||
        rknn_matmul_set_io_mem(k.ctx, k.C, &at.C) != RKNN_SUCC) {
        return false;
    }
    k.cur = idx;
    return true;
}

typedef std::vector<std::vector<ggml_rknpu2_kernel *>> ggml_rknpu2_kernels; // [column slice][K chunk]

// caller holds the mutex
static bool ggml_rknpu2_get_kernels(ggml_rknpu2_state & state, const ggml_rknpu2_plan & plan, ggml_rknpu2_kernels & kernels) {
    kernels.assign(plan.slices.size(), {});
    for (size_t s = 0; s < plan.slices.size(); s++) {
        for (size_t c = 0; c < plan.chunks.size(); c++) {
            ggml_rknpu2_kernel * k = ggml_rknpu2_get_kernel(state, plan.prec, (int) c, plan.chunks[c], plan.slices[s].nc, plan.slices[s].core);
            if (k == nullptr) {
                return false;
            }
            kernels[s].push_back(k);
        }
    }
    return true;
}

// dequantize one weight row to float, works for F32, F16 and every quantized type
static void ggml_rknpu2_row_to_float(const ggml_tensor * src0, int64_t row, float * dst, int64_t K) {
    const char * p = (const char *) src0->data + row * src0->nb[1];

    if (src0->type == GGML_TYPE_F32) {
        memcpy(dst, p, K * sizeof(float));
        return;
    }
    if (src0->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) p, dst, K);
        return;
    }
    ggml_get_type_traits(src0->type)->to_float(p, dst, K);
}

static void ggml_rknpu2_free_weight(ggml_rknpu2_state & state, ggml_rknpu2_weight & w) {
    for (auto & bs : w.B) {
        for (rknn_tensor_mem * b : bs) {
            if (b != nullptr) {
                rknn_destroy_mem(state.root, b);
            }
        }
    }
    if (w.block != nullptr) {
        rknn_destroy_mem(state.root, w.block);
    }
    w.B.clear();
    w.block = nullptr;
}

// every piece of a weight starts on its own page
static size_t ggml_rknpu2_piece_bytes(const ggml_rknpu2_plan & plan, int64_t Kc, int64_t nc) {
    return ((size_t) (Kc * nc) * ggml_rknpu2_elem_size(plan.prec) + 4095) / 4096 * 4096;
}

// NPU bytes one weight takes, summed over its column slices and K chunks
static size_t ggml_rknpu2_weight_bytes(const ggml_rknpu2_plan & plan) {
    size_t n = 0;
    for (const ggml_rknpu2_slice & s : plan.slices) {
        for (int64_t Kc : plan.chunks) {
            n += ggml_rknpu2_piece_bytes(plan, Kc, s.nc);
        }
    }
    return n;
}

// convert output columns [n0, n1) of a slice, ptrs holds the start of each K chunk
static void ggml_rknpu2_convert_columns(const ggml_tensor * src0, const ggml_rknpu2_soc & soc, const ggml_rknpu2_plan & plan,
                                        const ggml_rknpu2_slice & slice, uint8_t * const * ptrs, ggml_rknpu2_weight & w,
                                        int64_t n0, int64_t n1) {
    const int64_t K       = src0->ne[0];
    const int64_t k_align = ggml_rknpu2_k_align(soc, plan.prec);
    const int64_t n_align = ggml_rknpu2_n_align(soc, plan.prec);
    const size_t  es      = ggml_rknpu2_elem_size(plan.prec);

    std::vector<float>   rowf((size_t) K);
    std::vector<uint8_t> col((size_t) K * es);

    for (int64_t n = n0; n < n1; n++) {
        ggml_rknpu2_row_to_float(src0, slice.n0 + n, rowf.data(), K);

        int64_t k0 = 0;
        for (size_t c = 0; c < plan.chunks.size(); c++) {
            const int64_t Kc = plan.chunks[c];
            const float * x  = rowf.data() + k0;
            if (plan.prec == GGML_RKNPU2_INT8) {
                // one scale per output column and K chunk, finer than the NPU's own per tensor one
                const float amax = ggml_rknpu2_absmax(x, Kc);
                w.scale[c][(size_t) (slice.n0 + n)] = amax / 127.0f;
                ggml_rknpu2_to_int8(x, (int8_t *) col.data(), Kc, amax > 0.0f ? 127.0f / amax : 0.0f);
            } else {
                ggml_rknpu2_to_fp16(x, (ggml_fp16_t *) col.data(), Kc, 1.0f);
            }
            ggml_rknpu2_put_column(ptrs[c], col.data(), n, Kc, k_align, n_align, es);
            k0 += Kc;
        }
    }
}

// caller holds the mutex
static ggml_rknpu2_weight * ggml_rknpu2_get_weight(ggml_rknpu2_state & state, const ggml_tensor * src0, const ggml_rknpu2_plan & plan) {
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];

    const ggml_rknpu2_weight_key key = { src0->data, K, N, src0->type };
    const uint64_t               fp  = ggml_rknpu2_fingerprint(src0);

    auto it = state.weights.find(key);
    if (it != state.weights.end()) {
        if (it->second.fingerprint == fp) {
            return &it->second;
        }
        // the address was reused by different data, drop the stale copy
        ggml_rknpu2_free_weight(state, it->second);
        state.bytes_used -= it->second.bytes;
        state.weights.erase(it);
        // a new B buffer can get the address of a freed one, so force a rebind
        for (auto & kit : state.kernels) {
            kit.second.bound_B = nullptr;
        }
    }

    const int64_t t0 = ggml_time_us();

    // the reservation made by supports_op becomes real usage below, or is dropped on failure
    size_t reserved = 0;
    auto   rit      = state.reserved.find(key);
    if (rit != state.reserved.end()) {
        reserved = rit->second;
        state.bytes_reserved -= reserved;
        state.reserved.erase(rit);
    }

    const size_t need = ggml_rknpu2_weight_bytes(plan);
    if (state.bytes_cap > 0 && reserved < need && state.bytes_used + state.bytes_reserved + need > state.bytes_cap) {
        GGML_LOG_WARN("%s: a %lld x %lld weight does not fit in GGML_RKNPU2_MEM_MB\n", __func__, (long long) K, (long long) N);
        return nullptr;
    }

    ggml_rknpu2_weight w;
    w.fingerprint = fp;
    w.bytes       = need;
    // rknn_tensor_mem offsets are signed 32 bit
    w.block       = need <= INT32_MAX ? rknn_create_mem(state.root, (uint32_t) need) : nullptr;
    bool   ok     = w.block != nullptr;
    size_t off    = 0;

    std::vector<std::vector<uint8_t *>> ptrs(plan.slices.size()); // [column slice][K chunk]
    for (size_t s = 0; s < plan.slices.size() && ok; s++) {
        w.B.emplace_back();
        for (int64_t Kc : plan.chunks) {
            const int64_t     nc = plan.slices[s].nc;
            rknn_tensor_mem * b  = rknn_create_mem_from_fd(state.root, w.block->fd, w.block->virt_addr,
                                                           (uint32_t) ((size_t) (Kc * nc) * ggml_rknpu2_elem_size(plan.prec)), (int32_t) off);
            ok = ok && b != nullptr;
            w.B[s].push_back(b);
            ptrs[s].push_back((uint8_t *) w.block->virt_addr + off);
            off += ggml_rknpu2_piece_bytes(plan, Kc, nc);
        }
    }
    if (!ok) {
        GGML_LOG_WARN("%s: out of NPU memory for a %lld x %lld weight\n", __func__, (long long) K, (long long) N);
        ggml_rknpu2_free_weight(state, w);
        return nullptr;
    }
    if (plan.prec == GGML_RKNPU2_INT8) {
        w.scale.assign(plan.chunks.size(), std::vector<float>((size_t) N));
    }

    // the one-time conversion is the slow part of the first prompt, so it uses every thread.
    // Threads take blocks of columns that are whole native layout blocks, so none share memory.
    const int64_t step = ggml_rknpu2_n_align(state.soc, plan.prec) * 2;
    std::vector<std::pair<size_t, int64_t>> todo; // (slice, first column)
    for (size_t s = 0; s < plan.slices.size(); s++) {
        for (int64_t n = 0; n < plan.slices[s].nc; n += step) {
            todo.push_back({ s, n });
        }
    }
    std::atomic<size_t> next{0};
    state.workers.run((size_t) state.n_threads - 1, [&](size_t) {
        for (size_t i; (i = next.fetch_add(1)) < todo.size();) {
            const ggml_rknpu2_slice & slice = plan.slices[todo[i].first];
            ggml_rknpu2_convert_columns(src0, state.soc, plan, slice, ptrs[todo[i].first].data(), w,
                                        todo[i].second, std::min(todo[i].second + step, slice.nc));
        }
    });
    if (rknn_mem_sync(state.root, w.block, RKNN_MEMORY_SYNC_TO_DEVICE) != RKNN_SUCC) {
        ggml_rknpu2_free_weight(state, w);
        return nullptr;
    }

    state.bytes_used += w.bytes;
    state.stats.n_weights++;
    state.stats.us_upload += ggml_time_us() - t0;

    auto res = state.weights.emplace(key, std::move(w));
    return &res.first->second;
}

// correctness net for the rare case the NPU path gives up after the scheduler committed
static void ggml_rknpu2_mul_mat_cpu(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int64_t M) {
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];

    float * d = (float *) dst->data;

    // ponytail: plain loops, this only runs when the NPU refuses work it already accepted
    std::vector<float> row(K);
    for (int64_t n = 0; n < N; n++) {
        ggml_rknpu2_row_to_float(src0, n, row.data(), K);
        for (int64_t m = 0; m < M; m++) {
            const float * x = (const float *) src1->data + m * K;
            float acc = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                acc += row[k] * x[k];
            }
            d[m * N + n] = acc;
        }
    }
}

// activation rows [m0, m1) of one batch to the NPU's input buffers. The K chunks share
// nothing but the source, and every core reads the same copy.
static void ggml_rknpu2_convert_rows(ggml_rknpu2_state & state, const ggml_rknpu2_plan & plan, const std::vector<ggml_rknpu2_kernel *> & kernels,
                                     const float * x0, int64_t K, int64_t m0, int64_t m1) {
    int64_t k0 = 0;
    for (size_t c = 0; c < plan.chunks.size(); c++) {
        const int64_t Kc    = plan.chunks[c];
        void *        A     = kernels[c]->A->virt_addr;
        float *       scale = state.row_scale.data() + c * state.m_max;

        for (int64_t m = m0; m < m1; m++) {
            const float * x    = x0 + m * K + k0;
            const float   amax = ggml_rknpu2_absmax(x, Kc);

            if (plan.prec == GGML_RKNPU2_INT8) {
                // a row with inf or NaN has no useful scale, let it come out as NaN like on the CPU
                scale[m] = amax / 127.0f;
                ggml_rknpu2_to_int8(x, (int8_t *) A + m * Kc, Kc, amax > 0.0f && std::isfinite(amax) ? 127.0f / amax : 0.0f);
                if (!std::isfinite(amax)) {
                    scale[m] = NAN;
                }
            } else if (amax < 65504.0f || !std::isfinite(amax)) {
                ggml_rknpu2_to_fp16(x, (ggml_fp16_t *) A + m * Kc, Kc, 1.0f);
                scale[m] = 1.0f;
            } else {
                // fp16 overflows above 65504, scale such rows by a power of two and undo it on C
                int e;
                frexpf(amax / 32768.0f, &e);
                ggml_rknpu2_to_fp16(x, (ggml_fp16_t *) A + m * Kc, Kc, ldexpf(1.0f, -e));
                scale[m] = ldexpf(1.0f, e);
            }
        }
        k0 += Kc;
    }
}

// run every K chunk of one column slice for one batch, on one NPU core
static bool ggml_rknpu2_run_slice(const ggml_rknpu2_state & state, const ggml_rknpu2_plan & plan, size_t s,
                                  const std::vector<ggml_rknpu2_kernel *> & kernels, const ggml_rknpu2_weight & w,
                                  float * dst, int64_t rows, int64_t N, ggml_rknpu2_stats & stats) {
    const ggml_rknpu2_slice & slice = plan.slices[s];

    for (size_t c = 0; c < plan.chunks.size(); c++) {
        ggml_rknpu2_kernel * kernel = kernels[c];

        const int64_t t0 = ggml_time_us();
        if (kernel->bound_B != w.B[s][c]) {
            if (rknn_matmul_set_io_mem(kernel->ctx, w.B[s][c], &kernel->attrs[kernel->cur].B) != RKNN_SUCC) {
                kernel->cur = -1;
                return false;
            }
            kernel->bound_B = w.B[s][c];
        }

        const int64_t t1 = ggml_time_us();
        if (rknn_matmul_run(kernel->ctx) != RKNN_SUCC) {
            return false;
        }

        const int64_t t2 = ggml_time_us();
        if (rknn_mem_sync(kernel->ctx, kernel->C, RKNN_MEMORY_SYNC_FROM_DEVICE) != RKNN_SUCC) {
            return false;
        }

        // this slice owns columns [n0, n0+nc) of every row, other slices own the rest
        const float * scale = state.row_scale.data() + c * state.m_max;
        for (int64_t m = 0; m < rows; m++) {
            float *      d  = dst + m * N + slice.n0;
            const void * cm = (const uint8_t *) kernel->C->virt_addr + (size_t) (m * slice.nc) * 4;
            if (plan.prec == GGML_RKNPU2_INT8) {
                ggml_rknpu2_store_int32(d, (const int32_t *) cm, w.scale[c].data() + slice.n0, slice.nc, scale[m], c > 0);
            } else {
                ggml_rknpu2_store_fp32(d, (const float *) cm, slice.nc, scale[m], c > 0);
            }
        }

        stats.n_jobs++;
        stats.us_bind   += t1 - t0;
        stats.us_run    += t2 - t1;
        stats.us_output += ggml_time_us() - t2;
    }
    return true;
}

// one batch of at most m_max rows. Caller holds the mutex.
static bool ggml_rknpu2_run_batch(ggml_rknpu2_state & state, const ggml_rknpu2_plan & plan, ggml_rknpu2_kernels & kernels,
                                  const ggml_rknpu2_weight & w, const float * src, float * dst, int64_t rows, int64_t K, int64_t N) {
    const int64_t t0 = ggml_time_us();

    for (size_t s = 0; s < plan.slices.size(); s++) {
        for (size_t c = 0; c < plan.chunks.size(); c++) {
            if (!ggml_rknpu2_set_batch(state, plan.prec, (int) c, plan.slices[s].core, *kernels[s][c], rows)) {
                return false;
            }
        }
    }

    // waking the workers costs more than converting a small batch here
    state.row_scale.resize(plan.chunks.size() * (size_t) state.m_max);
    const int64_t n_part = rows * K < 200000 ? 1 : state.n_threads;
    state.workers.run((size_t) n_part - 1, [&](size_t i) {
        ggml_rknpu2_convert_rows(state, plan, kernels[0], src, K, rows * (int64_t) i / n_part, rows * ((int64_t) i + 1) / n_part);
    });

    for (size_t c = 0; c < plan.chunks.size(); c++) {
        ggml_rknpu2_kernel * k     = kernels[0][c];
        const size_t         used  = (size_t) (rows * plan.chunks[c]) * ggml_rknpu2_elem_size(plan.prec);
        const size_t         total = k->attrs[k->cur].A.size;
        memset((uint8_t *) k->A->virt_addr + used, 0, total - used);
        // NPU memory is cacheable, the CPU writes to A must reach the device
        if (rknn_mem_sync(state.root, k->A, RKNN_MEMORY_SYNC_TO_DEVICE) != RKNN_SUCC) {
            return false;
        }
    }
    state.stats.us_input += ggml_time_us() - t0;

    // each core takes its own slices, core 0 is driven by this thread
    const size_t n_lanes = plan.slices[0].core < 0 ? 1 : (size_t) state.n_cores;

    std::vector<char>              done(n_lanes, 0);
    std::vector<ggml_rknpu2_stats> stats(n_lanes);
    state.workers.run(n_lanes - 1, [&](size_t lane) {
        for (size_t s = lane; s < plan.slices.size(); s += n_lanes) {
            if (!ggml_rknpu2_run_slice(state, plan, s, kernels[s], w, dst, rows, N, stats[lane])) {
                return;
            }
        }
        done[lane] = 1;
    });

    for (const ggml_rknpu2_stats & st : stats) {
        state.stats.n_jobs    += st.n_jobs;
        state.stats.us_bind   += st.us_bind;
        state.stats.us_run    += st.us_run;
        state.stats.us_output += st.us_output;
    }
    return std::find(done.begin(), done.end(), 0) == done.end();
}

// true when the NPU did the work, false when it fell back to the CPU loop
static bool ggml_rknpu2_mul_mat(ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    // src0 is 2D so every src1 column is an independent row of one flat matmul
    const int64_t M = src1->ne[1] * src1->ne[2] * src1->ne[3];

    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);

    ggml_rknpu2_plan    plan;
    ggml_rknpu2_kernels kernels;

    const bool ok = ggml_rknpu2_make_plan(state, src0->type, K, N, plan) && ggml_rknpu2_get_kernels(state, plan, kernels);

    ggml_rknpu2_weight * w = ok ? ggml_rknpu2_get_weight(state, src0, plan) : nullptr;
    if (w == nullptr) {
        // the scheduler already gave us this node, so this call must take the scalar path.
        // Remember the weight, so supports_op declines it and the CPU backend gets it next
        // time. Without this every later call retries the same failed allocation.
        const ggml_rknpu2_weight_key key = { src0->data, K, N, src0->type };
        state.rejected_weights.insert(key);
        auto rit = state.reserved.find(key);
        if (rit != state.reserved.end()) {
            state.bytes_reserved -= rit->second;
            state.reserved.erase(rit);
        }
        if (!state.warned_fallback) {
            GGML_LOG_WARN("%s: could not place a %lld x %lld weight on the NPU, this one matmul "
                          "runs on the slow CPU path and the tensor stays on the CPU backend "
                          "after that (raise GGML_RKNPU2_MEM_MB if this is unexpected)\n",
                          __func__, (long long) K, (long long) N);
            state.warned_fallback = true;
        }
        ggml_rknpu2_mul_mat_cpu(src0, src1, dst, M);
        return false;
    }

    const int64_t t0 = ggml_time_us();
    for (int64_t m0 = 0; m0 < M; m0 += state.m_max) {
        if (!ggml_rknpu2_run_batch(state, plan, kernels, *w, (const float *) src1->data + m0 * K, (float *) dst->data + m0 * N,
                                   std::min(state.m_max, M - m0), K, N)) {
            GGML_LOG_WARN("%s: NPU matmul failed, using the slow CPU path\n", __func__);
            ggml_rknpu2_mul_mat_cpu(src0, src1, dst, M);
            return false;
        }
    }
    state.stats.n_matmul++;
    state.stats.us_total += ggml_time_us() - t0;
    return true;
}

static void ggml_rknpu2_print_stats(const ggml_rknpu2_state & state) {
    const ggml_rknpu2_stats & s = state.stats;
    if (!state.print_stats || s.n_matmul == 0) {
        return;
    }
    const int n = state.n_cores;
    GGML_LOG_INFO("ggml_rknpu2: %lld matmuls in %.1f ms, %lld NPU jobs. Weights: %lld in %.1f ms, %zu MB of NPU memory\n",
                  (long long) s.n_matmul, s.us_total / 1e3, (long long) s.n_jobs, (long long) s.n_weights, s.us_upload / 1e3,
                  state.bytes_used / (1024 * 1024));
    GGML_LOG_INFO("ggml_rknpu2: input %.1f ms, then per core: attach %.1f ms, NPU %.1f ms, output %.1f ms\n",
                  s.us_input / 1e3, s.us_bind / 1e3 / n, s.us_run / 1e3 / n, s.us_output / 1e3 / n);
}

// backend interface

static const char * ggml_backend_rknpu2_get_name(ggml_backend_t backend) {
    return "RKNPU2";

    GGML_UNUSED(backend);
}

static void ggml_backend_rknpu2_free(ggml_backend_t backend) {
    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (--state.n_backends == 0) {
            ggml_rknpu2_print_stats(state);
            state.stats = ggml_rknpu2_stats();
            for (auto & it : state.weights) {
                ggml_rknpu2_free_weight(state, it.second);
            }
            state.weights.clear();
            for (auto & it : state.kernels) {
                rknn_matmul_destroy(it.second.ctx);
            }
            state.kernels.clear();
            for (auto * pool : { &state.inputs, &state.outputs }) {
                for (auto & it : *pool) {
                    for (auto & view : it.second.views) {
                        if (view.second != nullptr) {
                            rknn_destroy_mem(state.root, view.second);
                        }
                    }
                    if (it.second.block != nullptr) {
                        rknn_destroy_mem(state.root, it.second.block);
                    }
                }
                pool->clear();
            }
            if (state.root != 0) {
                rknn_matmul_destroy(state.root);
                state.root = 0;
            }
            state.rejected.clear();
            state.rejected_weights.clear();
            state.reserved.clear();
            state.workers.shutdown();
            state.announced      = false;
            state.availability   = -1;
            state.bytes_used     = 0;
            state.bytes_reserved = 0;
        }
    }
    delete backend;
}

static enum ggml_status ggml_backend_rknpu2_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    bool used_npu = false;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
                used_npu = ggml_rknpu2_mul_mat(node) || used_npu;
                break;

            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    // say once that the NPU really runs, so nobody has to guess from the speed
    if (used_npu) {
        ggml_rknpu2_state & state = ggml_rknpu2_get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.announced) {
            state.announced = true;
            GGML_LOG_INFO("ggml_rknpu2: the NPU is working, it has taken its first prompt batch\n");
        }
    }

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(backend);
}

static struct ggml_backend_i rknpu2_backend_i = {
    /* .get_name                = */ ggml_backend_rknpu2_get_name,
    /* .free                    = */ ggml_backend_rknpu2_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rknpu2_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_rknpu2_guid(void) {
    static ggml_guid guid = { 0x7b, 0x14, 0x9a, 0x3e, 0xd2, 0x50, 0x4c, 0x81, 0xb6, 0x0f, 0x27, 0xe8, 0x93, 0x5a, 0xc4, 0x66 };
    return &guid;
}

ggml_backend_t ggml_backend_rknpu2_init(void) {
    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        ggml_rknpu2_probe(state);
        state.n_backends++;
    }

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rknpu2_guid(),
        /* .iface   = */ rknpu2_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_rknpu2_reg(), 0),
        /* .context = */ nullptr,
    };

    return backend;
}

bool ggml_backend_is_rknpu2(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rknpu2_guid());
}

// device interface

static const char * ggml_backend_rknpu2_device_get_name(ggml_backend_dev_t dev) {
    return "RKNPU2";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_rknpu2_device_get_description(ggml_backend_dev_t dev) {
    static std::string desc = [] {
        ggml_rknpu2_state & state = ggml_rknpu2_get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        ggml_rknpu2_probe(state);
        return std::string("Rockchip NPU (") + state.soc.name + ")";
    }();
    return desc.c_str();

    GGML_UNUSED(dev);
}

static void ggml_backend_rknpu2_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // the NPU shares system memory, nothing separate to report
    *free  = 0;
    *total = 0;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_rknpu2_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;

    GGML_UNUSED(dev);
}

static void ggml_backend_rknpu2_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rknpu2_device_get_name(dev);
    props->description = ggml_backend_rknpu2_device_get_description(dev);
    props->type        = ggml_backend_rknpu2_device_get_type(dev);
    ggml_backend_rknpu2_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_rknpu2_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_rknpu2_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rknpu2_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_rknpu2_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_rknpu2_supports_mul_mat(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // src0 must be a plain 2D weight, src1 and dst flat, so the whole thing is one matmul
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    // the weight copy on the NPU is cached, so the data must not change between runs
    if (src0->buffer == NULL || src0->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // no_alloc model loads (llama.cpp memory fit) have weights without data, nothing to cache
    if (src0->data == NULL) {
        return false;
    }

    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);

    ggml_rknpu2_probe(state);
    if (state.availability != 1) {
        return false;
    }

    if (src0->type == GGML_TYPE_F32) {
        // the NPU only does fp16, that would silently lose precision the CPU keeps
        if (!state.f32_weights) {
            if (!state.warned_f32) {
                GGML_LOG_INFO("%s: skipping F32 weights, set GGML_RKNPU2_F32_WEIGHTS=1 to offload them in fp16\n", __func__);
                state.warned_f32 = true;
            }
            return false;
        }
    } else if (src0->type != GGML_TYPE_F16 && ggml_get_type_traits(src0->type)->to_float == NULL) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1] * src1->ne[2] * src1->ne[3];

    ggml_rknpu2_plan plan;
    if (M < state.m_min || !ggml_rknpu2_make_plan(state, src0->type, K, N, plan)) {
        return false;
    }

    const ggml_rknpu2_weight_key key = { src0->data, K, N, src0->type };

    // a weight that already failed to land on the NPU is never offered again
    if (state.rejected_weights.count(key)) {
        return false;
    }

    // build the contexts here rather than at compute time. The documented shape limits are
    // not exact for every chip, and once the scheduler hands us a node we can only fall
    // back to a slow scalar loop. Failing here instead sends the node to the CPU backend
    // and its fast kernels. Contexts are cached, so this runs once per shape.
    ggml_rknpu2_kernels kernels;
    if (!ggml_rknpu2_get_kernels(state, plan, kernels)) {
        return false;
    }

    // the scheduler asks for every node before any of them runs, so room is reserved here.
    // Checking only the bytes already uploaded would accept every weight of a big model.
    if (state.bytes_cap > 0 && state.weights.find(key) == state.weights.end() && state.reserved.find(key) == state.reserved.end()) {
        const size_t need = ggml_rknpu2_weight_bytes(plan);
        if (state.bytes_used + state.bytes_reserved + need > state.bytes_cap) {
            return false;
        }
        state.reserved[key]   = need;
        state.bytes_reserved += need;
    }

    return true;
}

static bool ggml_backend_rknpu2_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
            return ggml_backend_rknpu2_supports_mul_mat(op);

        default:
            return false;
    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_rknpu2_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (ggml_backend_buft_is_host(buft)) {
        return true;
    }

    // repacked weights use a CPU only layout, so the NPU never gets them
    static std::atomic<bool> warned_repack{false};
    if (strcmp(ggml_backend_buft_name(buft), "CPU_REPACK") == 0 && !warned_repack.exchange(true)) {
        GGML_LOG_INFO("%s: weights in CPU_REPACK buffers stay on the CPU, run with --no-repack (llama-bench: --repack 0) to offload them to the NPU\n", __func__);
    }
    return false;

    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_rknpu2_device_i = {
    /* .get_name             = */ ggml_backend_rknpu2_device_get_name,
    /* .get_description      = */ ggml_backend_rknpu2_device_get_description,
    /* .get_memory           = */ ggml_backend_rknpu2_device_get_memory,
    /* .get_type             = */ ggml_backend_rknpu2_device_get_type,
    /* .get_props            = */ ggml_backend_rknpu2_device_get_props,
    /* .init_backend         = */ ggml_backend_rknpu2_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_rknpu2_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_rknpu2_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_rknpu2_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rknpu2_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

static const char * ggml_backend_rknpu2_reg_get_name(ggml_backend_reg_t reg) {
    return "RKNPU2";

    GGML_UNUSED(reg);
}

// only list the NPU when it can be used, so --list-devices tells the truth on a board
// without the driver or without permission (a backend built in, not loaded at run time,
// is registered either way)
static size_t ggml_backend_rknpu2_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    ggml_rknpu2_probe(state);
    return state.availability == 1 ? 1 : 0;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_rknpu2_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_rknpu2_device = {
        /* .iface   = */ ggml_backend_rknpu2_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_rknpu2_device;

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static const struct ggml_backend_reg_i ggml_backend_rknpu2_reg_i = {
    /* .get_name         = */ ggml_backend_rknpu2_reg_get_name,
    /* .get_device_count = */ ggml_backend_rknpu2_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rknpu2_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_rknpu2_reg(void) {
    static struct ggml_backend_reg ggml_backend_rknpu2_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rknpu2_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rknpu2_reg;
}

static int ggml_backend_rknpu2_score(void) {
    ggml_rknpu2_state & state = ggml_rknpu2_get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    ggml_rknpu2_probe(state);
    return state.availability == 1 ? 1 : 0;
}

GGML_BACKEND_DL_IMPL(ggml_backend_rknpu2_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_rknpu2_score)
