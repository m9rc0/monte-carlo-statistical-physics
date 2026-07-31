#include "./coreFunctions.h"

#ifndef MY_ISING
#define MY_ISING

typedef struct{
  Lattice *lattice;
  int8_t *spins;
} IsingLattice;

IsingLattice *initiateIsinglattice(int L, int dim);
void freeIsingLattice(IsingLattice *isingLattice);
LookUpTable *build_lut_ising(int dim, double beta);
void free_lut_ising(LookUpTable *lut);

static inline double ising_delta_e(const int8_t *spins, const int *neighbors, int z, int current_spin) {
    int neighbor_sum = 0;
    for (int k = 0; k < z; k++) {
        // neighbors[k] is the index of the neighboring site.
        // We use it to look up the actual spin value in the spins array.
        neighbor_sum += spins[neighbors[k]];
    }
    // dE = 2 * spin * sum(neighbor_spins)
    return 2.0 * current_spin * neighbor_sum;
}

static inline int8_t ising_flip(int8_t current_spin) {
    return -current_spin;
}

void metropolis_sweep_ising(Lattice *lat, int8_t *spins, SimulationState *state, LookUpTable *lut, RNGState *rngs, int8_t parity);

double calculateMagnetizationIsing(IsingLattice *lattice);
double calculateEnergyIsing(IsingLattice *lattice);
#endif
