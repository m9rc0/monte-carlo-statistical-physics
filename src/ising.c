#include "../include/coreFunctions.h"
#include "../include/ising.h"
#include "../include/metropolis.h"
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

LookUpTable *build_lut_ising(int dim, double beta) {
    LookUpTable *lut = malloc(sizeof(LookUpTable));
    if (!lut) return NULL;

    lut->size = 2 * dim + 1;
    lut->table = malloc(lut->size * sizeof(double));
    if (!lut->table) {
        free(lut);
        return NULL;
    }

    for (int i = 0; i < lut->size; i++) {
        lut->table[i] = exp(-2.0 * beta * i);
    }

    return lut;
}


// Memory cleanup helper
void free_lut_ising(LookUpTable *lut) {
    if (!lut) return;
    free(lut->table);
    free(lut);
}

  
double calculateMagnetizationIsing(IsingLattice *lattice)
{
  double m = 0;
  int num_sites = lattice->lattice->num_sites;
  for (int i = 0; i < num_sites; i++)
    {
      m += (double)lattice->spins[i];
    }

  return m/((double)num_sites);
}

double calculateEnergyIsing(IsingLattice *lattice)
{
  double e = 0;
  int num_sites = lattice->lattice->num_sites;
  int nNeighbours = lattice->lattice->nNeighbours;
  int neighbour_sum, index; 
  for (int i = 0; i < num_sites; i++)
    {
      neighbour_sum = 0;
      for (int j = 0; j < nNeighbours; j++)
	{
	  index = lattice->lattice->adjacencyList[i*nNeighbours+j];
	  neighbour_sum += lattice->spins[index];
	}
      e += lattice->spins[i]*neighbour_sum;
    }
  return 0.5*e/((double)num_sites);
}

DEFINE_METROPOLIS_SWEEP(
    metropolis_sweep_ising,
    int8_t,
    ising_delta_e,
    ising_flip
)
