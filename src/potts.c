#include "../include/coreFunctions.h"
#include "../include/potts.h"
#include <omp.h>
#include <time.h>
#include <stdlib.h>
#include <math.h>

PottsLattice *initiatePottsLattice(int L, int dim, int q)
{
    PottsLattice *pottsLattice = malloc(sizeof(PottsLattice));
    if (!pottsLattice) return NULL;

    pottsLattice->lattice = initiateLattice(L, dim);
    pottsLattice->spins = malloc(pottsLattice->lattice->num_sites * sizeof(uint8_t));
    pottsLattice->q = q;

    RNGState *rng = malloc(sizeof(RNGState));
    rng_init(rng, (uint64_t)time(NULL), (uint64_t)(uintptr_t)rng);

    for (int i = 0; i < pottsLattice->lattice->num_sites; i++) {
        pottsLattice->spins[i] = (uint8_t)(rng_next(rng) % q);
    }

    free(rng);
    return pottsLattice;
}

void freePottsLattice(PottsLattice *pottsLattice)
{
    if (!pottsLattice) return;
    freeLattice(pottsLattice->lattice);
    free(pottsLattice->spins);
    free(pottsLattice);
}

LookUpTable *build_lut_potts(int dim, double beta) {
    LookUpTable *lut = malloc(sizeof(LookUpTable));
    if (!lut) return NULL;

    lut->size = 2 * dim + 1;
    lut->table = malloc(lut->size * sizeof(double));
    if (!lut->table) {
        free(lut);
        return NULL;
    }

    for (int i = 0; i < lut->size; i++) {
        lut->table[i] = exp(-1.0 * beta * i);
    }

    return lut;
}

void free_lut_potts(LookUpTable *lut) {
    if (!lut) return;
    free(lut->table);
    free(lut);
}

void metropolis_sweep_potts(Lattice *lat, uint8_t *spins, int q, SimulationState *state, LookUpTable *lut, RNGState *rngs, int8_t parity) {
    int z = lat->nNeighbours;
    double sweep_dE = 0.0;

    _Pragma("omp parallel")
    {
        int tid = omp_get_thread_num();
        RNGState *local_rng = &rngs[tid];

        _Pragma("omp for reduction(+:sweep_dE)")
        for (int i = 0; i < lat->num_sites; i++) {
            if (lat->subLattice[i] != parity) continue;

            uint8_t s_old = spins[i];
            
            // Uniformly select candidate s_new from the remaining q - 1 states
            uint32_t rand_val = rng_next(local_rng);
            uint8_t offset = 1 + (rand_val % (q - 1));
            uint8_t s_new = (s_old + offset) % q;

            // Calculate bond matches with neighbors
            int n_old = 0;
            int n_new = 0;
            const int *neighbors = lat->adjacencyList + i * z;
            for (int k = 0; k < z; k++) {
                uint8_t nb_spin = spins[neighbors[k]];
                if (nb_spin == s_old) n_old++;
                if (nb_spin == s_new) n_new++;
            }

            int dE = n_old - n_new;

            if (dE <= 0 || rng_next_double(local_rng) < lut_get(lut, dE)) {
                spins[i] = s_new;
                sweep_dE += (double)dE;
            }
        }
    }
    state->energy += sweep_dE;
}

double calculateEnergyPotts(PottsLattice *pottsLattice)
{
    double total_energy = 0.0;
    int num_sites = pottsLattice->lattice->num_sites;
    int nNeighbours = pottsLattice->lattice->nNeighbours;
    
    for (int i = 0; i < num_sites; i++) {
        uint8_t s_i = pottsLattice->spins[i];
        int matches = 0;
        for (int j = 0; j < nNeighbours; j++) {
            int nb_idx = pottsLattice->lattice->adjacencyList[i * nNeighbours + j];
            if (pottsLattice->spins[nb_idx] == s_i) {
                matches++;
            }
        }
        total_energy -= matches;
    }
    // Divide by 2 (each bond counted twice) and by total sites
    return 0.5 * total_energy / ((double)num_sites);
}

double calculateMagnetizationPotts(PottsLattice *pottsLattice)
{
    int num_sites = pottsLattice->lattice->num_sites;
    int q = pottsLattice->q;
    if (num_sites == 0 || q <= 1) return 0.0;

    int *counts = calloc(q, sizeof(int));
    for (int i = 0; i < num_sites; i++) {
        counts[pottsLattice->spins[i]]++;
    }

    int max_count = 0;
    for (int s = 0; s < q; s++) {
        if (counts[s] > max_count) {
            max_count = counts[s];
        }
    }
    free(counts);

    double max_fraction = (double)max_count / (double)num_sites;
    return (q * max_fraction - 1.0) / (q - 1.0);
}
