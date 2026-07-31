#include "../include/coreFunctions.h"
#include <stdlib.h>

Lattice *initiateLattice(int L, int dim)
{
  Lattice *lattice;
  int nNeighbours;
  lattice = malloc(sizeof(Lattice));

  int total_sites = 1;
  for (int d = 0; d < dim; d++) {
    total_sites *= L;
  }
  
  lattice->num_sites = total_sites;
  nNeighbours = 2*dim;
  lattice->nNeighbours = nNeighbours;
  lattice->adjacencyList = malloc(lattice->num_sites*nNeighbours*sizeof(int));
  lattice->subLattice = calloc(lattice->num_sites, sizeof(int8_t));
  // main loop for initialization
  for (int i = 0; i < lattice->num_sites; i++)
    {
      for (int j = 0; j < nNeighbours; j++)
        {
          // Determine which dimension this neighbor belongs to (0 for x, 1 for y, etc.)
          int d = j / 2;
          
          // Calculate memory stride for the current dimension (L^d)
          int stride = 1;
          for (int k = 0; k < d; k++) {
              stride *= L;
          }
          
          // Find the 1D coordinate along dimension d
          int x_d = (i / stride) % L;
          
          // Assign forward neighbor for even j, backward neighbor for odd j
          if (j % 2 == 0) 
            {
              // Forward direction (+1) with periodic boundaries
              if (x_d == L - 1) {
                  lattice->adjacencyList[nNeighbours*i+j] = i - (L - 1) * stride;
              } else {
                  lattice->adjacencyList[nNeighbours*i+j] = i + stride;
              }
            } 
          else 
            {
              // Backward direction (-1) with periodic boundaries
              if (x_d == 0) {
                  lattice->adjacencyList[nNeighbours*i+j] = i + (L - 1) * stride;
              } else {
                  lattice->adjacencyList[nNeighbours*i+j] = i - stride;
              }
            }
        }
      // Generalized checkerboard sublattice assignment
      int coordinate_sum = 0;
        int temp_index = i;
        
        // Extract the coordinate for each dimension and sum them
        for (int d = 0; d < dim; d++) {
	  coordinate_sum += (temp_index % L);
            temp_index /= L; // Shift down to calculate the next dimension's coordinate
        }
        
        // Assign parity: 0 for "black" sites, 1 for "white" sites
        lattice->subLattice[i] = coordinate_sum % 2;
    }


  return lattice;
}

void freeLattice(Lattice *lattice)
{
    if (lattice == NULL) {
        return;
    }

    // Free internal dynamically allocated arrays
    if (lattice->adjacencyList != NULL) {
        free(lattice->adjacencyList);
    }

    if (lattice->subLattice != NULL)
      {
	free(lattice->subLattice);
      }
    
    // Free the main lattice structure
    free(lattice);
}

void rng_init(RNGState *rng, uint64_t initstate, uint64_t initseq) 
{
    rng->state = 0U;
    // The increment must be odd. We shift and bitwise OR to ensure this.
    rng->inc = (initseq << 1u) | 1u;
    
    // Step the generator twice to mix the seed and sequence
    rng_next(rng);
    rng->state += initstate;
    rng_next(rng);
}

// Generates a uniformly distributed 32-bit random integer
uint32_t rng_next(RNGState *rng) 
{
    uint64_t oldstate = rng->state;
    
    // Advance internal state (LCG step)
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    
    // Output function (XSH RR: xorshift and rotate)
    uint32_t xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    uint32_t rot = oldstate >> 59u;
    
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

// Generates a uniformly distributed double in the range [0, 1)
double rng_next_double(RNGState *rng) 
{
    // Divide by 2^32 to map [0, 4294967295] to [0.0, 1.0)
    // 4294967296.0 is 2^32 represented as a double constant
    return (double)rng_next(rng) / 4294967296.0;
}
