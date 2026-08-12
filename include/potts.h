#ifndef MY_POTTS
#define MY_POTTS

#include "./coreFunctions.h"
#include <stdint.h>

typedef struct {
  Lattice *lattice;
  uint8_t *spins;
  int q;
} PottsLattice;

PottsLattice *initiatePottsLattice(int L, int dim, int q);
void freePottsLattice(PottsLattice *pottsLattice);

LookUpTable *build_lut_potts(int dim, double beta);
void free_lut_potts(LookUpTable *lut);

void metropolis_sweep_potts(Lattice *lat, uint8_t *spins, int q, SimulationState *state, LookUpTable *lut, RNGState *rngs, int8_t parity);

double calculateMagnetizationPotts(PottsLattice *pottsLattice);
double calculateEnergyPotts(PottsLattice *pottsLattice);

#endif
