#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../include/ising.h"
#include <omp.h>
#include "../include/coreFunctions.h"

int main()
{
  IsingLattice *l;
  double T = 2.3;
  int L = 500;
  l = initiateIsinglattice(L, 2);
  SimulationState state;
  LookUpTable *lut;
  
  state.temperature = T;
  state.beta = 1.0/T;
  state.total_steps = 0;
  state.magnetization = malloc(sizeof(double));
  state.magnetization[0] = calculateMagnetizationIsing(l);
  state.energy = calculateEnergyIsing(l);

  lut = build_lut_ising(2, state.beta);
  
  int num_threads = omp_get_max_threads();
  RNGState *rngs = malloc(num_threads * sizeof(RNGState));

  for (int i = 0; i < num_threads; i++)
    {
      // XOR the time with a heavily shifted thread ID to guarantee unique seeds
      uint64_t unique_seed = time(NULL) ^ (i * 0x9E3779B97F4A7C15ULL);
      rng_init(rngs + i, unique_seed, i);      
    }
  
  
  
  for (int i = 0; i < 200000; i++)
    {
      metropolis_sweep_ising(l->lattice, l->spins, &state, lut, rngs, 0);
      metropolis_sweep_ising(l->lattice, l->spins, &state, lut, rngs, 1);
    }
  
  fprintf(stderr, "%lf\n", calculateMagnetizationIsing(l));
  
  for (int i = 0; i < L; i++)
    {
      for (int j = 0; j < L; j++)
	{
	  printf("%i ", l->spins[i*L+j]);
	}
      printf("\n");
    }
  freeIsingLattice(l);
  return 9;
}
