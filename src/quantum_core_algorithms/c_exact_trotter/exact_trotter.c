/*
 * Exact Trotter Evolution - Cache-Aware Optimized C Implementation
 *
 * Key features:
 * 1. Runtime CPU cache detection (Linux /sys filesystem)
 * 2. Dynamic block_bits based on L2 cache size
 * 3. Dynamic thread count based on data size vs cache boundaries
 * 4. exp_table compression: n+1 elements instead of N (popcount indexing)
 * 5. FWHT+phase fusion: merge phase multiplication into first butterfly stage
 * 6. F64 and F32 versions via macro-generated code
 *
 * Environment variables:
 *   TROTTER_BLOCK_BITS  - Override block size (power of 2, range 10-20)
 *   TROTTER_NUM_THREADS - Override thread count
 *   TROTTER_DEBUG       - Enable runtime diagnostics (set to "1")
 */

#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdint.h>
#include <unistd.h>      /* sysconf for POSIX cache detection */
#include <stdatomic.h>   /* C11 atomics for thread-safe cache detection */

#ifdef _OPENMP
#include <omp.h>
#endif

#include "exact_trotter.h"

/*============================================================================*/
/* Cache Detection (Linux /sys filesystem)                                     */
/*============================================================================*/

typedef struct {
    size_t l1d_size;
    size_t l2_size;
    size_t l3_size;
} CacheInfo;

static CacheInfo g_cache_info = {0, 0, 0};
static atomic_int g_cache_detected = 0;  /* 0=not started, 1=in progress, 2=complete */

/* Parse cache size string: "1280K", "512K", "32768", "8M" */
static size_t parse_cache_size(const char* str) {
    size_t val = 0;
    char unit = 0;
    if (sscanf(str, "%zu%c", &val, &unit) >= 1) {
        if (unit == 'K' || unit == 'k') val *= 1024;
        else if (unit == 'M' || unit == 'm') val *= 1024 * 1024;
    }
    return val;
}

/* Read a single value from /sys file */
static size_t read_sys_value(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char buf[64];
    size_t val = 0;
    if (fgets(buf, sizeof(buf), f)) {
        val = parse_cache_size(buf);
    }
    fclose(f);
    return val;
}

/* Read integer from /sys file */
static int read_sys_int(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int val = -1;
    if (fscanf(f, "%d", &val) != 1) val = -1;
    fclose(f);
    return val;
}

/* Check if cache index is a data cache (Data or Unified) */
static int is_data_cache(int index) {
    char path[128];
    char buf[64];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu0/cache/index%d/type", index);
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return 0; }
    fclose(f);
    return (strstr(buf, "Data") || strstr(buf, "Unified")) ? 1 : 0;
}

static void detect_cache_info(void) {
    /* Thread-safe: check if already complete */
    if (atomic_load(&g_cache_detected) == 2) return;

    /* Atomic compare-exchange to ensure single execution */
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_cache_detected, &expected, 1)) {
        /* Another thread is detecting or has completed; spin wait for completion */
        while (atomic_load(&g_cache_detected) != 2) { }
        return;
    }

    /* Method 1: sysconf (POSIX, works on Linux/macOS) */
    #ifdef _SC_LEVEL1_DCACHE_SIZE
    {
        long val = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (val > 0) g_cache_info.l1d_size = (size_t)val;
    }
    #endif
    #ifdef _SC_LEVEL2_CACHE_SIZE
    {
        long val = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (val > 0) g_cache_info.l2_size = (size_t)val;
    }
    #endif
    #ifdef _SC_LEVEL3_CACHE_SIZE
    {
        long val = sysconf(_SC_LEVEL3_CACHE_SIZE);
        if (val > 0) g_cache_info.l3_size = (size_t)val;
    }
    #endif

    /* Method 2: Linux /sys filesystem (more reliable on Linux) */
    #ifdef __linux__
    if (g_cache_info.l1d_size == 0 || g_cache_info.l2_size == 0 || g_cache_info.l3_size == 0) {
        for (int i = 0; i < 5; i++) {
            char level_path[128], size_path[128];
            snprintf(level_path, sizeof(level_path),
                     "/sys/devices/system/cpu/cpu0/cache/index%d/level", i);
            snprintf(size_path, sizeof(size_path),
                     "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);

            int level = read_sys_int(level_path);
            if (level < 1) continue;
            if (!is_data_cache(i)) continue;

            size_t sz = read_sys_value(size_path);
            if (sz == 0) continue;

            if (level == 1 && g_cache_info.l1d_size == 0) {
                g_cache_info.l1d_size = sz;
            } else if (level == 2 && g_cache_info.l2_size == 0) {
                g_cache_info.l2_size = sz;
            } else if (level == 3 && g_cache_info.l3_size == 0) {
                g_cache_info.l3_size = sz;
            }
        }
    }
    #endif

    /* Conservative fallback defaults */
    if (g_cache_info.l1d_size == 0) g_cache_info.l1d_size = 32 * 1024;     /* 32 KB */
    if (g_cache_info.l2_size == 0)  g_cache_info.l2_size = 256 * 1024;     /* 256 KB */
    if (g_cache_info.l3_size == 0)  g_cache_info.l3_size = 8 * 1024 * 1024; /* 8 MB */

    /* Mark detection complete */
    atomic_store(&g_cache_detected, 2);

    /* Runtime debug output */
    char* debug_env = getenv("TROTTER_DEBUG");
    if (debug_env && debug_env[0] == '1') {
        fprintf(stderr, "[ExactTrotter] Cache detected: L1d=%zuKB, L2=%zuKB, L3=%zuMB\n",
                g_cache_info.l1d_size / 1024,
                g_cache_info.l2_size / 1024,
                g_cache_info.l3_size / (1024 * 1024));
    }
}

/*============================================================================*/
/* Dynamic Parameter Calculation                                               */
/*============================================================================*/

/*
 * Calculate optimal block_bits from L2 cache size.
 *
 * Strategy:
 * - Block should fit in ~75% of L2 cache
 * - We access two arrays during FWHT: state and phase_z_half
 * - So available = L2 * 0.75 / 2
 * - block_elements = available / element_size
 * - block_bits = floor(log2(block_elements))
 *
 * Range: [10, 20] (2^10 = 1K to 2^20 = 1M elements)
 *
 * Note: non-static for unit testing
 */
int calc_block_bits(size_t l2_size, size_t elem_size) {
    size_t available = (l2_size * 3 / 4) / 2;
    size_t max_elements = available / elem_size;

    int bits = 0;
    while ((1UL << (bits + 1)) <= max_elements && bits < 20) {
        bits++;
    }

    if (bits < 10) bits = 10;
    if (bits > 20) bits = 20;
    return bits;
}

/*
 * Calculate minimum n_qubits for blocking to be beneficial.
 *
 * Blocking adds overhead (loop setup, synchronization).
 * Only beneficial when data significantly exceeds L3 cache.
 *
 * Rule: Enable blocking when data size > 2 * L3
 * Minimum: 18 (blocking overhead not worth it below this)
 *
 * Note: non-static for unit testing
 */
int calc_min_n_blocking(size_t l3_size, size_t elem_size) {
    size_t threshold = l3_size * 2;
    size_t threshold_elements = threshold / elem_size;

    int min_n = 0;
    while ((1UL << min_n) < threshold_elements && min_n < 30) {
        min_n++;
    }

    if (min_n < 18) min_n = 18;
    return min_n;
}

/*
 * Calculate optimal thread count based on data size and cache boundaries.
 *
 * Principles:
 * - If data fits in single-core L2: 1 thread (no sharing overhead)
 * - If data fits in L3: 2 threads (shared L3)
 * - If data fits in 4*L3: 4 threads
 * - Larger: use all available threads
 */
static int calc_threads(size_t N, size_t elem_size, size_t l2, size_t l3, int max_threads) {
#ifdef _OPENMP
    size_t data_size = N * elem_size;
    if (data_size <= l2) return 1;
    if (data_size <= l3) return (max_threads < 2) ? max_threads : 2;
    if (data_size <= l3 * 4) return (max_threads < 4) ? max_threads : 4;
    return max_threads;
#else
    (void)N; (void)elem_size; (void)l2; (void)l3; (void)max_threads;
    return 1;
#endif
}

/*============================================================================*/
/* Type-Generic FWHT via Macros                                                */
/*                                                                             */
/* Generate both F64 and F32 versions from single code template                */
/*============================================================================*/

/*
 * FWHT_SIMPLE: Non-blocked version for small problems
 */
#define DEFINE_FWHT_SIMPLE(SUFFIX, CTYPE)                                      \
static void fwht_simple_##SUFFIX(CTYPE* data, size_t N, int num_threads) {     \
    (void)num_threads;                                                         \
    size_t h = 1;                                                              \
    while (h < N) {                                                            \
        _Pragma("omp parallel for if(N >= 1024)")                              \
        for (size_t i = 0; i < N; i += h * 2) {                                \
            for (size_t j = i; j < i + h; j++) {                               \
                CTYPE x = data[j];                                             \
                CTYPE y = data[j + h];                                         \
                data[j] = x + y;                                               \
                data[j + h] = x - y;                                           \
            }                                                                  \
        }                                                                      \
        h *= 2;                                                                \
    }                                                                          \
}

/*
 * FWHT_BLOCKED: Cache-blocked version for large problems
 * Phase 1: Within-block transforms (parallel, cache-friendly)
 * Phase 2: Cross-block butterflies (sequential or limited parallel)
 */
#define DEFINE_FWHT_BLOCKED(SUFFIX, CTYPE)                                     \
static void fwht_blocked_##SUFFIX(                                             \
    CTYPE* data, size_t N, int n_qubits,                                       \
    int num_threads, int block_bits, int min_n                                 \
) {                                                                            \
    (void)num_threads;                                                         \
    if (n_qubits < min_n) {                                                    \
        fwht_simple_##SUFFIX(data, N, num_threads);                            \
        return;                                                                \
    }                                                                          \
    int actual_bits = (n_qubits > block_bits) ? block_bits : (n_qubits - 1);   \
    size_t block_size = (size_t)1 << actual_bits;                              \
    size_t num_blocks = N / block_size;                                        \
                                                                               \
    /* Phase 1: within-block (parallel over blocks) */                         \
    _Pragma("omp parallel for schedule(static)")                               \
    for (size_t bi = 0; bi < num_blocks; bi++) {                               \
        size_t base = bi * block_size;                                         \
        for (int stage = 0; stage < actual_bits; stage++) {                    \
            size_t h = (size_t)1 << stage;                                     \
            for (size_t i = 0; i < block_size; i += 2 * h) {                   \
                for (size_t j = 0; j < h; j++) {                               \
                    size_t idx1 = base + i + j;                                \
                    size_t idx2 = idx1 + h;                                    \
                    CTYPE x = data[idx1];                                      \
                    CTYPE y = data[idx2];                                      \
                    data[idx1] = x + y;                                        \
                    data[idx2] = x - y;                                        \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    /* Phase 2: cross-block (memory-bound, with prefetching) */                 \
    for (int stage = actual_bits; stage < n_qubits; stage++) {                 \
        size_t h = (size_t)1 << stage;                                         \
        size_t num_pairs = N / (2 * h);                                        \
        _Pragma("omp parallel for schedule(static) if(num_pairs > 1)")         \
        for (size_t pi = 0; pi < num_pairs; pi++) {                            \
            size_t pbase = pi * 2 * h;                                         \
            /* Prefetch next iteration's data */                               \
            if (pi + 1 < num_pairs) {                                          \
                __builtin_prefetch(&data[(pi + 1) * 2 * h], 0, 1);             \
                __builtin_prefetch(&data[(pi + 1) * 2 * h + h], 0, 1);         \
            }                                                                  \
            for (size_t j = 0; j < h; j++) {                                   \
                size_t idx1 = pbase + j;                                       \
                size_t idx2 = idx1 + h;                                        \
                CTYPE x = data[idx1];                                          \
                CTYPE y = data[idx2];                                          \
                data[idx1] = x + y;                                            \
                data[idx2] = x - y;                                            \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

/*
 * FWHT_WITH_PHASE_SIMPLE: Fused phase multiplication into first stage
 */
#define DEFINE_FWHT_WITH_PHASE_SIMPLE(SUFFIX, CTYPE)                           \
static void fwht_with_phase_simple_##SUFFIX(                                   \
    CTYPE* data, size_t N, int n_qubits,                                       \
    const CTYPE* exp_table, int num_threads                                    \
) {                                                                            \
    (void)n_qubits; (void)num_threads;                                         \
    /* Stage 0: fuse phase multiplication into butterfly */                    \
    _Pragma("omp parallel for if(N >= 1024)")                                  \
    for (size_t j = 0; j < N; j += 2) {                                        \
        int pc0 = __builtin_popcountll(j);                                     \
        int pc1 = __builtin_popcountll(j + 1);                                 \
        CTYPE x = data[j] * exp_table[pc0];                                    \
        CTYPE y = data[j + 1] * exp_table[pc1];                                \
        data[j] = x + y;                                                       \
        data[j + 1] = x - y;                                                   \
    }                                                                          \
    /* Remaining stages */                                                     \
    size_t h = 2;                                                              \
    while (h < N) {                                                            \
        _Pragma("omp parallel for if(N >= 1024)")                              \
        for (size_t i = 0; i < N; i += h * 2) {                                \
            for (size_t j = i; j < i + h; j++) {                               \
                CTYPE x = data[j];                                             \
                CTYPE y = data[j + h];                                         \
                data[j] = x + y;                                               \
                data[j + h] = x - y;                                           \
            }                                                                  \
        }                                                                      \
        h *= 2;                                                                \
    }                                                                          \
}

/*
 * FWHT_WITH_PHASE_BLOCKED: Cache-blocked with fused phase
 */
#define DEFINE_FWHT_WITH_PHASE_BLOCKED(SUFFIX, CTYPE)                          \
static void fwht_with_phase_blocked_##SUFFIX(                                  \
    CTYPE* data, size_t N, int n_qubits,                                       \
    const CTYPE* exp_table, int num_threads,                                   \
    int block_bits, int min_n                                                  \
) {                                                                            \
    (void)num_threads;                                                         \
    if (n_qubits < min_n) {                                                    \
        fwht_with_phase_simple_##SUFFIX(data, N, n_qubits, exp_table, num_threads); \
        return;                                                                \
    }                                                                          \
    int actual_bits = (n_qubits > block_bits) ? block_bits : (n_qubits - 1);   \
    size_t block_size = (size_t)1 << actual_bits;                              \
    size_t num_blocks = N / block_size;                                        \
                                                                               \
    /* Phase 1: within-block with fused phase on first stage */                \
    _Pragma("omp parallel for schedule(static)")                               \
    for (size_t bi = 0; bi < num_blocks; bi++) {                               \
        size_t base = bi * block_size;                                         \
        /* Stage 0: fuse phase */                                              \
        for (size_t j = 0; j < block_size; j += 2) {                           \
            size_t idx0 = base + j;                                            \
            size_t idx1 = idx0 + 1;                                            \
            int pc0 = __builtin_popcountll(idx0);                              \
            int pc1 = __builtin_popcountll(idx1);                              \
            CTYPE x = data[idx0] * exp_table[pc0];                             \
            CTYPE y = data[idx1] * exp_table[pc1];                             \
            data[idx0] = x + y;                                                \
            data[idx1] = x - y;                                                \
        }                                                                      \
        /* Remaining stages within block */                                    \
        for (int stage = 1; stage < actual_bits; stage++) {                    \
            size_t h = (size_t)1 << stage;                                     \
            for (size_t i = 0; i < block_size; i += 2 * h) {                   \
                for (size_t j = 0; j < h; j++) {                               \
                    size_t idx1 = base + i + j;                                \
                    size_t idx2 = idx1 + h;                                    \
                    CTYPE x = data[idx1];                                      \
                    CTYPE y = data[idx2];                                      \
                    data[idx1] = x + y;                                        \
                    data[idx2] = x - y;                                        \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    /* Phase 2: cross-block (with prefetching) */                               \
    for (int stage = actual_bits; stage < n_qubits; stage++) {                 \
        size_t h = (size_t)1 << stage;                                         \
        size_t num_pairs = N / (2 * h);                                        \
        _Pragma("omp parallel for schedule(static) if(num_pairs > 1)")         \
        for (size_t pi = 0; pi < num_pairs; pi++) {                            \
            size_t pbase = pi * 2 * h;                                         \
            /* Prefetch next iteration's data */                               \
            if (pi + 1 < num_pairs) {                                          \
                __builtin_prefetch(&data[(pi + 1) * 2 * h], 0, 1);             \
                __builtin_prefetch(&data[(pi + 1) * 2 * h + h], 0, 1);         \
            }                                                                  \
            for (size_t j = 0; j < h; j++) {                                   \
                size_t idx1 = pbase + j;                                       \
                size_t idx2 = idx1 + h;                                        \
                CTYPE x = data[idx1];                                          \
                CTYPE y = data[idx2];                                          \
                data[idx1] = x + y;                                            \
                data[idx2] = x - y;                                            \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

/* Generate F64 (double complex) versions */
DEFINE_FWHT_SIMPLE(f64, double complex)
DEFINE_FWHT_BLOCKED(f64, double complex)
DEFINE_FWHT_WITH_PHASE_SIMPLE(f64, double complex)
DEFINE_FWHT_WITH_PHASE_BLOCKED(f64, double complex)

/* Generate F32 (float complex) versions */
DEFINE_FWHT_SIMPLE(f32, float complex)
DEFINE_FWHT_BLOCKED(f32, float complex)
DEFINE_FWHT_WITH_PHASE_SIMPLE(f32, float complex)
DEFINE_FWHT_WITH_PHASE_BLOCKED(f32, float complex)

/*============================================================================*/
/* F64 Public API                                                              */
/*============================================================================*/

TrotterEvolution* trotter_create(
    int n_qubits,
    const double* Ez,
    double a_z,
    double a_x,
    double dt,
    int num_threads
) {
    detect_cache_info();

    size_t N = (size_t)1 << n_qubits;
    size_t elem_size = sizeof(double complex);

    TrotterEvolution* te = (TrotterEvolution*)malloc(sizeof(TrotterEvolution));
    if (!te) {
        fprintf(stderr, "[ExactTrotter] FATAL: malloc failed for TrotterEvolution\n");
        return NULL;
    }
    te->n_qubits = n_qubits;
    te->N = N;
    te->a_z = a_z;
    te->a_x = a_x;
    te->dt = dt;

    /* Calculate cache-aware parameters */
    te->block_bits = calc_block_bits(g_cache_info.l2_size, elem_size);
    te->min_n_for_blocking = calc_min_n_blocking(g_cache_info.l3_size, elem_size);

    /* Calculate thread count */
    if (num_threads < 1) num_threads = 4;  /* default max */
    te->num_threads = calc_threads(N, elem_size,
                                   g_cache_info.l2_size,
                                   g_cache_info.l3_size,
                                   num_threads);

    /* Environment variable overrides */
    char* env_bb = getenv("TROTTER_BLOCK_BITS");
    if (env_bb) {
        int bb = atoi(env_bb);
        if (bb >= 10 && bb <= 20) te->block_bits = bb;
    }
    char* env_th = getenv("TROTTER_NUM_THREADS");
    if (env_th) {
        int th = atoi(env_th);
        if (th >= 1) te->num_threads = th;
    }

#ifdef _OPENMP
    omp_set_num_threads(te->num_threads);
#endif

    /* Debug output */
    char* debug_env = getenv("TROTTER_DEBUG");
    if (debug_env && debug_env[0] == '1') {
        fprintf(stderr, "[ExactTrotter F64] n=%d, block_bits=%d, min_n=%d, threads=%d\n",
                n_qubits, te->block_bits, te->min_n_for_blocking, te->num_threads);
    }

    /* Allocate phase_z_half (N elements) */
    te->phase_z_half = (double complex*)aligned_alloc(64, N * sizeof(double complex));
    if (!te->phase_z_half) {
        fprintf(stderr, "[ExactTrotter] FATAL: aligned_alloc failed for phase_z_half (N=%zu, bytes=%zu)\n",
                N, N * sizeof(double complex));
        free(te);
        return NULL;
    }
    double factor_z_half = -a_z * dt * 0.5;
    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        te->phase_z_half[i] = cexp(I * factor_z_half * Ez[i]);
    }

    /* Allocate exp_table (n+1 elements) */
    te->exp_table = (double complex*)aligned_alloc(64, (n_qubits + 1) * sizeof(double complex));
    if (!te->exp_table) {
        fprintf(stderr, "[ExactTrotter] FATAL: aligned_alloc failed for exp_table (n_qubits=%d)\n", n_qubits);
        free(te->phase_z_half);
        free(te);
        return NULL;
    }
    double factor_x = -a_x * dt;
    double norm_sq = 1.0 / (double)N;
    for (int k = 0; k <= n_qubits; k++) {
        te->exp_table[k] = norm_sq * cexp(I * factor_x * (n_qubits - 2 * k));
    }

    return te;
}

void trotter_evolve(
    TrotterEvolution* te,
    double complex* state,
    int steps
) {
    size_t N = te->N;
    int n_qubits = te->n_qubits;
    const double complex* phase_z_half = te->phase_z_half;
    const double complex* exp_table = te->exp_table;
    int num_threads = te->num_threads;
    int block_bits = te->block_bits;
    int min_n = te->min_n_for_blocking;

#ifdef _OPENMP
    omp_set_num_threads(num_threads);
#endif

    /* Prefetch exp_table into L1 cache (high temporal locality) */
    for (int k = 0; k <= n_qubits; k++) {
        __builtin_prefetch(&exp_table[k], 0, 3);
    }

    /* Initial half-step Z */
    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        state[i] *= phase_z_half[i];
    }

    /* Middle (steps - 1) complete cycles: X_full -> Z_full */
    for (int step = 0; step < steps - 1; step++) {
        fwht_blocked_f64(state, N, n_qubits, num_threads, block_bits, min_n);
        fwht_with_phase_blocked_f64(state, N, n_qubits, exp_table, num_threads, block_bits, min_n);

        #ifdef _OPENMP
        #pragma omp parallel for if(N >= 1024)
        #endif
        for (size_t i = 0; i < N; i++) {
            double complex ph = phase_z_half[i];
            state[i] *= ph * ph;
        }
    }

    /* Final cycle: X_full -> Z_half */
    fwht_blocked_f64(state, N, n_qubits, num_threads, block_bits, min_n);
    fwht_with_phase_blocked_f64(state, N, n_qubits, exp_table, num_threads, block_bits, min_n);

    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        state[i] *= phase_z_half[i];
    }
}

double trotter_get_a_z(TrotterEvolution* te) { return te->a_z; }
double trotter_get_a_x(TrotterEvolution* te) { return te->a_x; }
double trotter_get_dt(TrotterEvolution* te) { return te->dt; }
int trotter_get_n_qubits(TrotterEvolution* te) { return te->n_qubits; }
size_t trotter_get_N(TrotterEvolution* te) { return te->N; }

void trotter_free(TrotterEvolution* te) {
    if (te) {
        free(te->phase_z_half);
        free(te->exp_table);
        free(te);
    }
}

/*============================================================================*/
/* F32 Public API                                                              */
/*============================================================================*/

TrotterEvolutionF32* trotter_create_f32(
    int n_qubits,
    const float* Ez,
    float a_z,
    float a_x,
    float dt,
    int num_threads
) {
    detect_cache_info();

    size_t N = (size_t)1 << n_qubits;
    size_t elem_size = sizeof(float complex);

    TrotterEvolutionF32* te = (TrotterEvolutionF32*)malloc(sizeof(TrotterEvolutionF32));
    if (!te) {
        fprintf(stderr, "[ExactTrotter] FATAL: malloc failed for TrotterEvolutionF32\n");
        return NULL;
    }
    te->n_qubits = n_qubits;
    te->N = N;
    te->a_z = a_z;
    te->a_x = a_x;
    te->dt = dt;

    /* F32 has different block_bits due to smaller element size */
    te->block_bits = calc_block_bits(g_cache_info.l2_size, elem_size);
    te->min_n_for_blocking = calc_min_n_blocking(g_cache_info.l3_size, elem_size);

    if (num_threads < 1) num_threads = 4;
    te->num_threads = calc_threads(N, elem_size,
                                   g_cache_info.l2_size,
                                   g_cache_info.l3_size,
                                   num_threads);

    /* Environment overrides */
    char* env_bb = getenv("TROTTER_BLOCK_BITS");
    if (env_bb) {
        int bb = atoi(env_bb);
        if (bb >= 10 && bb <= 20) te->block_bits = bb;
    }
    char* env_th = getenv("TROTTER_NUM_THREADS");
    if (env_th) {
        int th = atoi(env_th);
        if (th >= 1) te->num_threads = th;
    }

#ifdef _OPENMP
    omp_set_num_threads(te->num_threads);
#endif

    char* debug_env = getenv("TROTTER_DEBUG");
    if (debug_env && debug_env[0] == '1') {
        fprintf(stderr, "[ExactTrotter F32] n=%d, block_bits=%d, min_n=%d, threads=%d\n",
                n_qubits, te->block_bits, te->min_n_for_blocking, te->num_threads);
    }

    /* Allocate phase_z_half */
    te->phase_z_half = (float complex*)aligned_alloc(64, N * sizeof(float complex));
    if (!te->phase_z_half) {
        fprintf(stderr, "[ExactTrotter] FATAL: aligned_alloc failed for phase_z_half F32 (N=%zu, bytes=%zu)\n",
                N, N * sizeof(float complex));
        free(te);
        return NULL;
    }
    float factor_z_half = -a_z * dt * 0.5f;
    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        te->phase_z_half[i] = cexpf(I * factor_z_half * Ez[i]);
    }

    /* Allocate exp_table */
    te->exp_table = (float complex*)aligned_alloc(64, (n_qubits + 1) * sizeof(float complex));
    if (!te->exp_table) {
        fprintf(stderr, "[ExactTrotter] FATAL: aligned_alloc failed for exp_table F32 (n_qubits=%d)\n", n_qubits);
        free(te->phase_z_half);
        free(te);
        return NULL;
    }
    float factor_x = -a_x * dt;
    float norm_sq = 1.0f / (float)N;
    for (int k = 0; k <= n_qubits; k++) {
        te->exp_table[k] = norm_sq * cexpf(I * factor_x * (n_qubits - 2 * k));
    }

    return te;
}

void trotter_evolve_f32(
    TrotterEvolutionF32* te,
    float complex* state,
    int steps
) {
    size_t N = te->N;
    int n_qubits = te->n_qubits;
    const float complex* phase_z_half = te->phase_z_half;
    const float complex* exp_table = te->exp_table;
    int num_threads = te->num_threads;
    int block_bits = te->block_bits;
    int min_n = te->min_n_for_blocking;

#ifdef _OPENMP
    omp_set_num_threads(num_threads);
#endif

    /* Prefetch exp_table into L1 cache (high temporal locality) */
    for (int k = 0; k <= n_qubits; k++) {
        __builtin_prefetch(&exp_table[k], 0, 3);
    }

    /* Initial half-step Z */
    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        state[i] *= phase_z_half[i];
    }

    /* Middle cycles */
    for (int step = 0; step < steps - 1; step++) {
        fwht_blocked_f32(state, N, n_qubits, num_threads, block_bits, min_n);
        fwht_with_phase_blocked_f32(state, N, n_qubits, exp_table, num_threads, block_bits, min_n);

        #ifdef _OPENMP
        #pragma omp parallel for if(N >= 1024)
        #endif
        for (size_t i = 0; i < N; i++) {
            float complex ph = phase_z_half[i];
            state[i] *= ph * ph;
        }
    }

    /* Final cycle */
    fwht_blocked_f32(state, N, n_qubits, num_threads, block_bits, min_n);
    fwht_with_phase_blocked_f32(state, N, n_qubits, exp_table, num_threads, block_bits, min_n);

    #ifdef _OPENMP
    #pragma omp parallel for if(N >= 1024)
    #endif
    for (size_t i = 0; i < N; i++) {
        state[i] *= phase_z_half[i];
    }
}

float trotter_get_a_z_f32(TrotterEvolutionF32* te) { return te->a_z; }
float trotter_get_a_x_f32(TrotterEvolutionF32* te) { return te->a_x; }
float trotter_get_dt_f32(TrotterEvolutionF32* te) { return te->dt; }
int trotter_get_n_qubits_f32(TrotterEvolutionF32* te) { return te->n_qubits; }
size_t trotter_get_N_f32(TrotterEvolutionF32* te) { return te->N; }

void trotter_free_f32(TrotterEvolutionF32* te) {
    if (te) {
        free(te->phase_z_half);
        free(te->exp_table);
        free(te);
    }
}

/*============================================================================*/
/* Debug/Diagnostic API                                                        */
/*============================================================================*/

void trotter_get_cache_info(size_t* l1d, size_t* l2, size_t* l3) {
    detect_cache_info();
    if (l1d) *l1d = g_cache_info.l1d_size;
    if (l2) *l2 = g_cache_info.l2_size;
    if (l3) *l3 = g_cache_info.l3_size;
}

int trotter_get_block_bits(TrotterEvolution* te) { return te->block_bits; }
int trotter_get_min_n_for_blocking(TrotterEvolution* te) { return te->min_n_for_blocking; }
int trotter_get_block_bits_f32(TrotterEvolutionF32* te) { return te->block_bits; }
int trotter_get_min_n_for_blocking_f32(TrotterEvolutionF32* te) { return te->min_n_for_blocking; }
