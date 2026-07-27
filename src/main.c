#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../include/ising.h"

int main()
{
  IsingLattice *l;
  double T = 1;
  l = initiateIsinglattice(10, 2);
  SimulationState state;
  LookUpTable *lut;
  
  state.temperature = T;
  state.beta = 1/T;
  state.total_steps = 0;
  state.magnetization = malloc(sizeof(double));
  state.magnetization[0] = calculateMagnetizationIsing(l);
  state.energy = calculateEnergyIsing(l);

  lut = build_lut(2, state.beta);
  
  RNGState *rng;
  rng = malloc(sizeof(RNGState));
  rng_init(rng, time(NULL), (uint64_t)(uintptr_t)rng);
  
  
  for (int i = 0; i < 100; i++)
    {
      metropolis_sweep_ising(l->lattice, l->spins, &state, lut, rng, 0);
    }
  
  printf("%lf\n", calculateMagnetizationIsing(l));
  
  for (int i = 0; i < 5; i++)
    {
      for (int j = 0; j < 5; j++)
	{
	  printf("%i ", l->spins[i*5+j]);
	}
      printf("\n");
    }
  freeIsingLattice(l);
  return 9;
}
