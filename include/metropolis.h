#ifndef METROPOLIS_MACRO_H
#define METROPOLIS_MACRO_H

#include "./coreFunctions.h"

#define DEFINE_METROPOLIS_SWEEP(FUNC_NAME, SPIN_TYPE, DELTA_E_FUNC, UPDATE_FUNC)  \
void FUNC_NAME(Lattice *lat, SPIN_TYPE *spins, SimulationState *state,            \
               LookUpTable *lut, RNGState *rng, int parity) {                     \
    int z = lat->nNeighbours;            \
    for (int i = 0; i < lat->num_sites; i++) {  \
      /* if (lat->sublattice[i] != parity) continue; */                           \
        SPIN_TYPE current_spin = spins[i];                                        \
        double dE = DELTA_E_FUNC(spins, lat->adjacencyList + i * z, z, current_spin); \
        if (dE <= 0 || rng_next_double(rng) < lut_get(lut, dE)) {                 \
            spins[i] = UPDATE_FUNC(current_spin);                                 \
            state->energy += dE;                                                  \
        }                                                                         \
    }                                                                             \
}

#endif
