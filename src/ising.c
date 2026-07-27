#include "../include/coreFunctions.h"
#include "../include/ising.h"
#include <time.h>
#include <stdlib.h>
#include <math.h>

IsingLattice *initiateIsinglattice(int L, int dim)
{
  IsingLattice *isingLattice;
  isingLattice = malloc(sizeof(IsingLattice));
  isingLattice->lattice = initiateLattice(L, dim);

  isingLattice->spins = malloc(isingLattice->lattice->num_sites*sizeof(int8_t));
  // spins are initially initialized randomly

  RNGState *rng;
  rng = malloc(sizeof(RNGState));
  rng_init(rng, time(NULL), (uint64_t)(uintptr_t)rng);
  
  for (int i = 0; i < isingLattice->lattice->num_sites; i++)
    {
      if (rng_next_double(rng) < 0.5)
	{
	  isingLattice->spins[i] = 1;
	}
      else
	{
	  isingLattice->spins[i] = -1;
	}
    }

  free(rng);
  return isingLattice;
}

void freeIsingLattice(IsingLattice *isingLattice)
{
  freeLattice(isingLattice->lattice);
  free(isingLattice->spins);
  free(isingLattice);
}

double *buildLUT(int dim, double beta)
{
  double *lut;
  // calcolo solo i valori di exp()
  lut = malloc((2*dim+1)*sizeof(double));

  for (int i = 0; i < 2*dim+1; i++)
    {
      lut[i] = exp(-2*beta*i);
    }
  return lut;
}
