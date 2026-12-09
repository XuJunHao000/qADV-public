/*
 * Discrete Grover Search - Header File
 *
 * High-performance C implementation with OpenMP parallelization.
 * Implements the standard Grover iteration: oracle phase flip + diffusion.
 *
 * One Grover iteration is O(N) — no FWHT needed:
 *   Step 1 (Oracle):    state[i] *= oracle_sign[i]   (parallel for)
 *   Step 2 (Diffusion): mean = sum(state)/N           (parallel reduction)
 *                        state[i] = 2*mean - state[i] (parallel for)
 *
 * Reference: Gao et al., Phys. Rev. Research 4, 023006 (2022)
 */

#ifndef GROVER_H
#define GROVER_H

#include <stddef.h>
#include <complex.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_qubits;
    size_t N;
    int num_threads;
    double* oracle_sign;    /* +1.0 or -1.0, length N */
    size_t count_marked;    /* number of marked states */
} GroverEvolution;

/*
 * Create GroverEvolution from energy vector and threshold.
 *
 * Marked states: Ez[i] <= E0 → oracle_sign[i] = -1.0
 * Unmarked states: Ez[i] > E0 → oracle_sign[i] = +1.0
 *
 * Args:
 *   n_qubits:    Number of qubits
 *   Ez:          Energy vector (2^n_qubits elements)
 *   E0:          Threshold energy
 *   num_threads: Number of OpenMP threads (0 = auto)
 *
 * Returns:
 *   Pointer to GroverEvolution (caller must free with grover_free)
 */
GroverEvolution* grover_create(
    int n_qubits,
    const double* Ez,
    double E0,
    int num_threads
);

/*
 * Apply Grover iterations in-place.
 *
 * Each iteration:
 *   1. Oracle: state[i] *= oracle_sign[i]
 *   2. Diffusion: state[i] = 2*mean - state[i], where mean = sum(state)/N
 *
 * Args:
 *   ge:         GroverEvolution handle
 *   state:      Complex state vector (2^n elements, modified in-place)
 *   iterations: Number of Grover iterations to apply
 */
void grover_iterate(
    GroverEvolution* ge,
    double complex* state,
    int iterations
);

/*
 * Initialize state to uniform superposition |s⟩ = (1/√N) Σ|i⟩.
 *
 * Args:
 *   ge:    GroverEvolution handle
 *   state: Complex state vector (2^n elements, overwritten)
 */
void grover_init_uniform(
    GroverEvolution* ge,
    double complex* state
);

/* Accessors */
size_t grover_get_count_marked(GroverEvolution* ge);
int grover_get_n_qubits(GroverEvolution* ge);
size_t grover_get_N(GroverEvolution* ge);

/* Free resources */
void grover_free(GroverEvolution* ge);

#ifdef __cplusplus
}
#endif

#endif /* GROVER_H */
