#ifndef MY_CORE
#define MY_CORE
#include <stdint.h>

// basic structure for the geometry of the lattice
typedef struct { 
  int num_sites; // could be changed to account for anisotropic lattices
  int nNeighbours;
  int *adjacencyList; // this records the positions of the neighbours in the lattice
  int8_t *subLattice; // has to be added for parallelization 
} Lattice;

// Thread-Safe Random Number Generator
typedef struct {
    uint64_t state;
    uint64_t inc;
} RNGState;       

// to keep track of the simulation state
typedef struct {
    double temperature;        
    double beta;               
    double energy;             
    double *magnetization;   
    long long total_steps;     
} SimulationState;

typedef struct {
    double *table;  // Pointer to precomputed exp(-2 * beta * i) values
    int size;       // Total size (2 * dim + 1)
} LookUpTable;

Lattice *initiateLattice(int L, int dim);
void freeLattice(Lattice *lattice);

void rng_init(RNGState *rng, uint64_t initstate, uint64_t initseq);
uint32_t rng_next(RNGState *rng);
double rng_next_double(RNGState *rng);

static inline double lut_get(const LookUpTable *lut, int index) {
    return lut->table[index];
}

#endif
