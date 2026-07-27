#include <stdio.h>
#include <stdlib.h>

#include "../include/ising.h"


int main()
{
  IsingLattice *l;
  
  l = initiateIsinglattice(5, 2);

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
