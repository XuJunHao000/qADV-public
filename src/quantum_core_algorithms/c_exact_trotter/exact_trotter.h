/*
 * Exact Trotter Evolution - Header File
 *
 * High-performance C implementation with cache-aware dynamic optimization:
 * - Runtime CPU cache detection (Linux /sys)
 * - Dynamic block_bits based on L2 cache size
 * - Dynamic thread count based on data size vs cache boundaries
 * - exp_table compression (n+1 elements via popcount)
 * - FWHT+phase fusion
 * - OpenMP parallelization
 * - F64 and F32 versions
 *
 * The Hamiltonian is: H = a_z * diag(Ez) + a_x * H_mix
 * where a_z and a_x are the diagonal and transverse field coefficients.
 * The C backend does not know about gamma/alpha/B_perp — it only receives
 * the final physical coefficients (a_z, a_x). Parameter interpretation
 * (Frobenius normalization, direct-field mode, etc.) lives in Julia.
 *
 * Environment variables:
 *   TROTTER_BLOCK_BITS  - Override block size (power of 2)
 *   TROTTER_NUM_THREADS - Override thread count
 *   TROTTER_DEBUG       - Enable runtime diagnostics (set to "1")
 */

#ifndef EXACT_TROTTER_H
#define EXACT_TROTTER_H

#include <stddef.h>
#include <complex.h>

#ifdef __cplusplus
extern "C" {
#endif

/*============================================================================*/
/* F64 (double complex) API                                                    */
/*============================================================================*/

typedef struct {
    int n_qubits;
    size_t N;
    double a_z;                    /* Diagonal (problem) coefficient */
    double a_x;                    /* Transverse field (mixer) coefficient */
    double dt;
    int num_threads;
    double complex* phase_z_half;  /* N elements */
    double complex* exp_table;     /* n+1 elements */
    /* Cache-aware optimization parameters */
    int block_bits;                /* Optimal block size for L2 cache */
    int min_n_for_blocking;        /* Min n_qubits for blocking benefit */
} TrotterEvolution;

/*
 * Create TrotterEvolution with precomputed phase tables.
 *
 * The Hamiltonian is H = a_z * diag(Ez) + a_x * H_mix.
 * Phase tables are precomputed as:
 *   phase_z_half[i] = exp(-i * a_z * dt/2 * Ez[i])
 *   exp_table[k]    = (1/N) * exp(-i * a_x * dt * (n - 2k))
 *
 * Args:
 *   n_qubits: Number of qubits
 *   Ez: Energy vector (2^n_qubits elements)
 *   a_z: Diagonal coefficient (problem Hamiltonian weight)
 *   a_x: Transverse field coefficient (mixer Hamiltonian weight)
 *   dt: Trotter time step
 *   num_threads: Number of OpenMP threads (0 = auto)
 *
 * Returns:
 *   Pointer to TrotterEvolution (caller must free with trotter_free)
 */
TrotterEvolution* trotter_create(
    int n_qubits,
    const double* Ez,
    double a_z,
    double a_x,
    double dt,
    int num_threads
);

/*
 * Evolve quantum state in-place.
 *
 * Args:
 *   te: TrotterEvolution handle
 *   state: Complex state vector (2^n_qubits elements, modified in-place)
 *   steps: Number of Trotter steps
 */
void trotter_evolve(
    TrotterEvolution* te,
    double complex* state,
    int steps
);

/* Accessors */
double trotter_get_a_z(TrotterEvolution* te);
double trotter_get_a_x(TrotterEvolution* te);
double trotter_get_dt(TrotterEvolution* te);
int trotter_get_n_qubits(TrotterEvolution* te);
size_t trotter_get_N(TrotterEvolution* te);

/* Free resources */
void trotter_free(TrotterEvolution* te);

/*============================================================================*/
/* F32 (float complex) API - 2x memory efficiency                             */
/*============================================================================*/

typedef struct {
    int n_qubits;
    size_t N;
    float a_z;
    float a_x;
    float dt;
    int num_threads;
    float complex* phase_z_half;   /* N elements */
    float complex* exp_table;      /* n+1 elements */
    int block_bits;
    int min_n_for_blocking;
} TrotterEvolutionF32;

TrotterEvolutionF32* trotter_create_f32(
    int n_qubits,
    const float* Ez,
    float a_z,
    float a_x,
    float dt,
    int num_threads
);

void trotter_evolve_f32(
    TrotterEvolutionF32* te,
    float complex* state,
    int steps
);

float trotter_get_a_z_f32(TrotterEvolutionF32* te);
float trotter_get_a_x_f32(TrotterEvolutionF32* te);
float trotter_get_dt_f32(TrotterEvolutionF32* te);
int trotter_get_n_qubits_f32(TrotterEvolutionF32* te);
size_t trotter_get_N_f32(TrotterEvolutionF32* te);
void trotter_free_f32(TrotterEvolutionF32* te);

/*============================================================================*/
/* Debug/Diagnostic API                                                        */
/*============================================================================*/

void trotter_get_cache_info(size_t* l1d, size_t* l2, size_t* l3);

int trotter_get_block_bits(TrotterEvolution* te);
int trotter_get_min_n_for_blocking(TrotterEvolution* te);
int trotter_get_block_bits_f32(TrotterEvolutionF32* te);
int trotter_get_min_n_for_blocking_f32(TrotterEvolutionF32* te);

#ifdef __cplusplus
}
#endif

#endif /* EXACT_TROTTER_H */
