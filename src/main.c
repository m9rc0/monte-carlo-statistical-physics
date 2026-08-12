#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <omp.h>

#include "../include/coreFunctions.h"
#include "../include/ising.h"
#include "../include/potts.h"

void run_ising_simulation(int L, double T, int sweeps, const char *outfile) {
    printf("--- Running Ising Model Simulation (2D, L=%d, T=%.3f, Sweeps=%d) ---\n", L, T, sweeps);
    IsingLattice *l = initiateIsinglattice(L, 2);
    SimulationState state;
    state.temperature = T;
    state.beta = 1.0 / T;
    state.total_steps = 0;
    state.magnetization = malloc(sizeof(double));
    state.magnetization[0] = calculateMagnetizationIsing(l);
    state.energy = calculateEnergyIsing(l);

    LookUpTable *lut = build_lut_ising(2, state.beta);
    int num_threads = omp_get_max_threads();
    RNGState *rngs = malloc(num_threads * sizeof(RNGState));

    for (int i = 0; i < num_threads; i++) {
        uint64_t unique_seed = time(NULL) ^ (i * 0x9E3779B97F4A7C15ULL);
        rng_init(rngs + i, unique_seed, i);
    }

    for (int step = 0; step < sweeps; step++) {
        metropolis_sweep_ising(l->lattice, l->spins, &state, lut, rngs, 0);
        metropolis_sweep_ising(l->lattice, l->spins, &state, lut, rngs, 1);
        state.total_steps++;
    }

    double final_m = calculateMagnetizationIsing(l);
    double final_e = calculateEnergyIsing(l);
    printf("Ising Final Energy: %lf | Final Magnetization: %lf\n", final_e, final_m);

    FILE *fp = fopen(outfile, "w");
    if (fp) {
        for (int i = 0; i < L; i++) {
            for (int j = 0; j < L; j++) {
                fprintf(fp, "%d ", l->spins[i * L + j]);
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
        printf("Spin configuration saved to %s\n", outfile);
    } else {
        perror("Error opening output file");
    }

    free_lut_ising(lut);
    free(rngs);
    free(state.magnetization);
    freeIsingLattice(l);
}

void run_potts_simulation(int L, int q, double T, int sweeps, const char *outfile) {
    printf("--- Running %d-State Potts Model Simulation (2D, L=%d, T=%.3f, Sweeps=%d) ---\n", q, L, T, sweeps);
    PottsLattice *l = initiatePottsLattice(L, 2, q);
    SimulationState state;
    state.temperature = T;
    state.beta = 1.0 / T;
    state.total_steps = 0;
    state.magnetization = malloc(sizeof(double));
    state.magnetization[0] = calculateMagnetizationPotts(l);
    state.energy = calculateEnergyPotts(l);

    LookUpTable *lut = build_lut_potts(2, state.beta);
    int num_threads = omp_get_max_threads();
    RNGState *rngs = malloc(num_threads * sizeof(RNGState));

    for (int i = 0; i < num_threads; i++) {
        uint64_t unique_seed = time(NULL) ^ (i * 0x9E3779B97F4A7C15ULL);
        rng_init(rngs + i, unique_seed, i);
    }

    for (int step = 0; step < sweeps; step++) {
        metropolis_sweep_potts(l->lattice, l->spins, q, &state, lut, rngs, 0);
        metropolis_sweep_potts(l->lattice, l->spins, q, &state, lut, rngs, 1);
        state.total_steps++;
        if ((step + 1) % (sweeps / 5 == 0 ? 1 : sweeps / 5) == 0) {
            double current_m = calculateMagnetizationPotts(l);
            double current_e = calculateEnergyPotts(l);
            printf("  Sweep %d/%d -> Energy: %.5f, Order Parameter (Mag): %.5f\n", step + 1, sweeps, current_e, current_m);
        }
    }

    double final_m = calculateMagnetizationPotts(l);
    double final_e = calculateEnergyPotts(l);
    printf("Potts Final Energy: %.5f | Final Order Parameter: %.5f\n", final_e, final_m);

    FILE *fp = fopen(outfile, "w");
    if (fp) {
        for (int i = 0; i < L; i++) {
            for (int j = 0; j < L; j++) {
                fprintf(fp, "%u ", (unsigned int)l->spins[i * L + j]);
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
        printf("Potts spin configuration saved to %s\n", outfile);
    } else {
        perror("Error opening output file");
    }

    free_lut_potts(lut);
    free(rngs);
    free(state.magnetization);
    freePottsLattice(l);
}

int main(int argc, char *argv[]) {
    if (argc >= 2 && strcmp(argv[1], "ising") == 0) {
        int L = (argc >= 3) ? atoi(argv[2]) : 500;
        double T = (argc >= 4) ? atof(argv[3]) : 2.3;
        int sweeps = (argc >= 5) ? atoi(argv[4]) : 2000;
        const char *outfile = (argc >= 6) ? argv[5] : "data/ising500.txt";
        run_ising_simulation(L, T, sweeps, outfile);
    } else {
        // Default to Potts model simulation
        int L = (argc >= 3) ? atoi(argv[2]) : 500;
        int q = (argc >= 4) ? atoi(argv[3]) : 5;
        double T = (argc >= 5) ? atof(argv[4]) : 0.70;
        int sweeps = (argc >= 6) ? atoi(argv[5]) : 3000;
        const char *outfile = (argc >= 7) ? argv[6] : "data/potts500.txt";
        run_potts_simulation(L, q, T, sweeps, outfile);
    }
    return 0;
}
