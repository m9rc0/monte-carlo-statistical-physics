#ifndef METROPOLIS_MACRO_H
#define METROPOLIS_MACRO_H

#include <omp.h>
#include "./coreFunctions.h"
#include <stdint.h>

#define DEFINE_METROPOLIS_SWEEP(FUNC_NAME, SPIN_TYPE, DELTA_E_FUNC, UPDATE_FUNC)  \
void FUNC_NAME(Lattice *lat, SPIN_TYPE *spins, SimulationState *state,            \
               LookUpTable *lut, RNGState *rngs, int8_t parity) {                    \
    int z = lat->nNeighbours;                                                     \
    double sweep_dE = 0.0;                                                        \
                                                                                  \
    _Pragma("omp parallel")                                                       \
    {                                                                             \
        int tid = omp_get_thread_num();                                           \
        RNGState *local_rng = &rngs[tid]; /* Independent RNG per thread */        \
                                                                                  \
        _Pragma("omp for reduction(+:sweep_dE)")                                  \
        for (int i = 0; i < lat->num_sites; i++) {                                \
            if (lat->subLattice[i] != parity) continue;                           \
                                                                                  \
            SPIN_TYPE current_spin = spins[i];                                    \
            double dE = DELTA_E_FUNC(spins, lat->adjacencyList + i * z, z, current_spin); \
                                                                                  \
            if (dE <= 0 || rng_next_double(local_rng) < lut_get(lut, dE)) {       \
                spins[i] = UPDATE_FUNC(current_spin);                             \
                sweep_dE += dE;                                                   \
            }                                                                     \
        }                                                                         \
    }                                                                             \
    state->energy += sweep_dE;                                                    \
}
#endif
