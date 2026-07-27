#include "./coreFunctions.h"

#ifndef MY_ISING
#define MY_ISING

typedef struct{
  Lattice *lattice;
  int8_t *spins;
} IsingLattice;

IsingLattice *initiateIsinglattice(int L, int dim);
void freeIsingLattice(IsingLattice *isingLattice);
double *buildLUT(int dim);
#endif
