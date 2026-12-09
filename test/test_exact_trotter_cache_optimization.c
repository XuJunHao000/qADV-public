/*
 * Unit tests for cache-aware optimization
 *
 * Compile: make test_cache
 * Run: ./test_cache
 *
 * Tests:
 * 1. Cache detection returns reasonable values
 * 2. Block bits calculation matches expected values
 * 3. trotter_create returns valid handle
 * 4. Memory allocation failure handled (if testable)
 */

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <complex.h>
#include "exact_trotter.h"

/* Expose internal functions for testing */
extern int calc_block_bits(size_t l2_size, size_t elem_size);
extern int calc_min_n_blocking(size_t l3_size, size_t elem_size);

/*============================================================================*/
/* Test: Cache Detection                                                       */
/*============================================================================*/

void test_cache_detection(void) {
    printf("Test: cache_detection\n");

    size_t l1d, l2, l3;
    trotter_get_cache_info(&l1d, &l2, &l3);

    printf("  Detected: L1d=%zuKB, L2=%zuKB, L3=%zuMB\n",
           l1d / 1024, l2 / 1024, l3 / (1024 * 1024));

    /* Sanity checks - any real CPU should have at least these */
    assert(l1d >= 16 * 1024);      /* At least 16KB L1d */
    assert(l2 >= 64 * 1024);       /* At least 64KB L2 */
    assert(l3 >= 1024 * 1024);     /* At least 1MB L3 */

    /* Upper bounds - no CPU has caches this large (yet) */
    assert(l1d <= 1024 * 1024);    /* L1d should be < 1MB */
    assert(l2 <= 64 * 1024 * 1024); /* L2 should be < 64MB */
    assert(l3 <= 1024 * 1024 * 1024); /* L3 should be < 1GB */

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Test: Block Bits Calculation                                                */
/*============================================================================*/

void test_block_bits_calculation(void) {
    printf("Test: block_bits_calculation\n");

    size_t elem_size_f64 = sizeof(double _Complex);  /* 16 bytes */
    size_t elem_size_f32 = sizeof(float _Complex);   /* 8 bytes */

    /* Test cases from feature request */

    /* 256KB L2, F64 -> block_bits = 13
     * available = 256K * 0.75 / 2 = 96K bytes = 6K elements -> 2^12.5 -> 12 or 13 */
    int bb_256k_f64 = calc_block_bits(256 * 1024, elem_size_f64);
    printf("  256KB L2, F64 -> block_bits=%d (expect 12-13)\n", bb_256k_f64);
    assert(bb_256k_f64 >= 12 && bb_256k_f64 <= 13);

    /* 1MB L2, F64 -> block_bits = 15
     * available = 1M * 0.75 / 2 = 384K bytes = 24K elements -> 2^14.5 -> 14 or 15 */
    int bb_1m_f64 = calc_block_bits(1024 * 1024, elem_size_f64);
    printf("  1MB L2, F64 -> block_bits=%d (expect 14-15)\n", bb_1m_f64);
    assert(bb_1m_f64 >= 14 && bb_1m_f64 <= 15);

    /* 1.28MB L2 (Tiger Lake), F64 -> block_bits = 14-15
     * available = 1.28M * 0.75 / 2 = 491K bytes = 30K elements -> 2^14.9 -> 14 or 15 */
    int bb_1280k_f64 = calc_block_bits(1280 * 1024, elem_size_f64);
    printf("  1.28MB L2, F64 -> block_bits=%d (expect 14-15)\n", bb_1280k_f64);
    assert(bb_1280k_f64 >= 14 && bb_1280k_f64 <= 15);

    /* 4MB L2, F64 -> block_bits = 17
     * available = 4M * 0.75 / 2 = 1.5M bytes = 96K elements -> 2^16.5 -> 16 or 17 */
    int bb_4m_f64 = calc_block_bits(4 * 1024 * 1024, elem_size_f64);
    printf("  4MB L2, F64 -> block_bits=%d (expect 16-17)\n", bb_4m_f64);
    assert(bb_4m_f64 >= 16 && bb_4m_f64 <= 17);

    /* F32 should have +1 block_bits compared to F64 (half the element size) */
    int bb_1280k_f32 = calc_block_bits(1280 * 1024, elem_size_f32);
    printf("  1.28MB L2, F32 -> block_bits=%d (expect F64+1=%d)\n", bb_1280k_f32, bb_1280k_f64 + 1);
    assert(bb_1280k_f32 == bb_1280k_f64 + 1);

    /* Test boundary conditions */
    /* Very small L2 should clamp to minimum 10 */
    int bb_tiny = calc_block_bits(16 * 1024, elem_size_f64);
    printf("  16KB L2 -> block_bits=%d (expect 10, minimum)\n", bb_tiny);
    assert(bb_tiny == 10);

    /* Very large L2 should clamp to maximum 20 */
    int bb_huge = calc_block_bits(1024 * 1024 * 1024, elem_size_f64);
    printf("  1GB L2 -> block_bits=%d (expect 20, maximum)\n", bb_huge);
    assert(bb_huge == 20);

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Test: Min N for Blocking Calculation                                        */
/*============================================================================*/

void test_min_n_calculation(void) {
    printf("Test: min_n_for_blocking_calculation\n");

    size_t elem_size_f64 = sizeof(double _Complex);

    /* 8MB L3 -> threshold = 16MB = 1M elements -> n = 20, but min is 18 */
    int min_n_8m = calc_min_n_blocking(8 * 1024 * 1024, elem_size_f64);
    printf("  8MB L3 -> min_n=%d (expect 18-20)\n", min_n_8m);
    assert(min_n_8m >= 18 && min_n_8m <= 21);

    /* 32MB L3 -> threshold = 64MB = 4M elements -> n = 22 */
    int min_n_32m = calc_min_n_blocking(32 * 1024 * 1024, elem_size_f64);
    printf("  32MB L3 -> min_n=%d (expect 22)\n", min_n_32m);
    assert(min_n_32m >= 21 && min_n_32m <= 23);

    /* Small L3 should clamp to minimum 18 */
    int min_n_tiny = calc_min_n_blocking(1 * 1024 * 1024, elem_size_f64);
    printf("  1MB L3 -> min_n=%d (expect 18, minimum)\n", min_n_tiny);
    assert(min_n_tiny == 18);

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Test: TrotterEvolution Create/Free                                          */
/*============================================================================*/

void test_trotter_create_valid(void) {
    printf("Test: trotter_create_returns_valid\n");

    int n = 10;
    size_t N = (size_t)1 << n;
    double* Ez = (double*)malloc(N * sizeof(double));
    assert(Ez != NULL);

    for (size_t i = 0; i < N; i++) {
        Ez[i] = (double)i / (double)N;
    }

    TrotterEvolution* te = trotter_create(n, Ez, 0.5, 0.1, 4, -1.0);
    assert(te != NULL);

    /* Verify parameters */
    assert(trotter_get_n_qubits(te) == n);
    assert(trotter_get_N(te) == N);

    /* Verify cache-aware parameters are in valid range */
    int bb = trotter_get_block_bits(te);
    int min_n = trotter_get_min_n_for_blocking(te);
    printf("  Created: n=%d, block_bits=%d, min_n=%d\n", n, bb, min_n);
    assert(bb >= 10 && bb <= 20);
    assert(min_n >= 18);

    trotter_free(te);
    free(Ez);

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Test: TrotterEvolutionF32 Create/Free                                       */
/*============================================================================*/

void test_trotter_create_f32_valid(void) {
    printf("Test: trotter_create_f32_returns_valid\n");

    int n = 10;
    size_t N = (size_t)1 << n;
    float* Ez = (float*)malloc(N * sizeof(float));
    assert(Ez != NULL);

    for (size_t i = 0; i < N; i++) {
        Ez[i] = (float)i / (float)N;
    }

    TrotterEvolutionF32* te = trotter_create_f32(n, Ez, 0.5f, 0.1f, 4, -1.0f);
    assert(te != NULL);

    /* Verify parameters */
    assert(trotter_get_n_qubits_f32(te) == n);
    assert(trotter_get_N_f32(te) == N);

    /* F32 should have block_bits +1 compared to F64 for same cache */
    int bb = trotter_get_block_bits_f32(te);
    printf("  Created F32: n=%d, block_bits=%d\n", n, bb);
    assert(bb >= 10 && bb <= 20);

    trotter_free_f32(te);
    free(Ez);

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Test: Evolve Preserves Normalization                                        */
/*============================================================================*/

void test_evolve_normalization(void) {
    printf("Test: evolve_preserves_normalization\n");

    int n = 12;
    size_t N = (size_t)1 << n;

    double* Ez = (double*)malloc(N * sizeof(double));
    double complex* state = (double complex*)aligned_alloc(64, N * sizeof(double complex));
    assert(Ez != NULL && state != NULL);

    /* Random energy */
    for (size_t i = 0; i < N; i++) {
        Ez[i] = (double)(i % 100) / 100.0 - 0.5;
    }

    /* Initialize to |0> */
    for (size_t i = 0; i < N; i++) {
        state[i] = 0.0;
    }
    state[0] = 1.0;

    TrotterEvolution* te = trotter_create(n, Ez, 0.5, 0.1, 4, 1.0);
    assert(te != NULL);

    /* Evolve */
    trotter_evolve(te, state, 10);

    /* Check normalization */
    double norm_sq = 0.0;
    for (size_t i = 0; i < N; i++) {
        norm_sq += creal(state[i]) * creal(state[i]) + cimag(state[i]) * cimag(state[i]);
    }

    printf("  After 10 steps: norm^2 = %.15f (expect 1.0)\n", norm_sq);
    assert(norm_sq > 0.999 && norm_sq < 1.001);  /* Allow small numerical error */

    trotter_free(te);
    free(state);
    free(Ez);

    printf("  PASS\n\n");
}

/*============================================================================*/
/* Main                                                                        */
/*============================================================================*/

int main(void) {
    printf("=== ExactTrotter Cache Optimization Unit Tests ===\n\n");

    test_cache_detection();
    test_block_bits_calculation();
    test_min_n_calculation();
    test_trotter_create_valid();
    test_trotter_create_f32_valid();
    test_evolve_normalization();

    printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
