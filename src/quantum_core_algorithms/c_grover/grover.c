/*
 * Discrete Grover Search - C Implementation with OpenMP
 *
 * Each Grover iteration is O(N):
 *   1. Oracle: element-wise multiply by ±1 (embarrassingly parallel)
 *   2. Diffusion: complex reduction + element-wise reflect (parallel reduction + parallel for)
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <complex.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "grover.h"

GroverEvolution* grover_create(
    int n_qubits,
    const double* Ez,
    double E0,
    int num_threads
) {
    size_t N = (size_t)1 << n_qubits;

    GroverEvolution* ge = (GroverEvolution*)malloc(sizeof(GroverEvolution));
    if (!ge) {
        fprintf(stderr, "[Grover] FATAL: malloc failed for GroverEvolution\n");
        return NULL;
    }

    ge->n_qubits = n_qubits;
    ge->N = N;
    ge->num_threads = (num_threads > 0) ? num_threads : 1;

    /* Allocate oracle_sign: +1.0 (unmarked) or -1.0 (marked) */
    ge->oracle_sign = (double*)aligned_alloc(64, N * sizeof(double));
    if (!ge->oracle_sign) {
        fprintf(stderr, "[Grover] FATAL: aligned_alloc failed for oracle_sign (N=%zu)\n", N);
        free(ge);
        return NULL;
    }

    size_t count = 0;
    for (size_t i = 0; i < N; i++) {
        if (Ez[i] <= E0) {
            ge->oracle_sign[i] = -1.0;
            count++;
        } else {
            ge->oracle_sign[i] = 1.0;
        }
    }
    ge->count_marked = count;

    return ge;
}

void grover_iterate(
    GroverEvolution* ge,
    double complex* state,
    int iterations
) {
    size_t N = ge->N;
    const double* oracle_sign = ge->oracle_sign;
    double inv_N = 1.0 / (double)N;

#ifdef _OPENMP
    omp_set_num_threads(ge->num_threads);
#endif

    for (int iter = 0; iter < iterations; iter++) {
        /* Step 1: Oracle — state[i] *= oracle_sign[i] */
        #ifdef _OPENMP
        #pragma omp parallel for if(N >= 1024)
        #endif
        for (size_t i = 0; i < N; i++) {
            state[i] *= oracle_sign[i];
        }

        /* Step 2: Diffusion — reflect about mean */
        /* 2a: Parallel reduction for complex mean */
        double sum_re = 0.0;
        double sum_im = 0.0;

        #ifdef _OPENMP
        #pragma omp parallel for reduction(+:sum_re, sum_im) if(N >= 1024)
        #endif
        for (size_t i = 0; i < N; i++) {
            sum_re += creal(state[i]);
            sum_im += cimag(state[i]);
        }

        double mean_re = sum_re * inv_N;
        double mean_im = sum_im * inv_N;
        double two_mean_re = 2.0 * mean_re;
        double two_mean_im = 2.0 * mean_im;

        /* 2b: Reflect about mean: state[i] = 2*mean - state[i] */
        #ifdef _OPENMP
        #pragma omp parallel for if(N >= 1024)
        #endif
        for (size_t i = 0; i < N; i++) {
            state[i] = (two_mean_re - creal(state[i]))
                      + I * (two_mean_im - cimag(state[i]));
        }
    }
}

void grover_init_uniform(
    GroverEvolution* ge,
    double complex* state
) {
    size_t N = ge->N;
    double amp = 1.0 / sqrt((double)N);

#ifdef _OPENMP
    omp_set_num_threads(ge->num_threads);
    #pragma omp parallel for if(N >= 1024)
#endif
    for (size_t i = 0; i < N; i++) {
        state[i] = amp;
    }
}

size_t grover_get_count_marked(GroverEvolution* ge) { return ge->count_marked; }
int grover_get_n_qubits(GroverEvolution* ge) { return ge->n_qubits; }
size_t grover_get_N(GroverEvolution* ge) { return ge->N; }

void grover_free(GroverEvolution* ge) {
    if (ge) {
        free(ge->oracle_sign);
        free(ge);
    }
}
