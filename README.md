# monte-carlo-statistical-physics
# Technical Architecture & Roadmap: C Monte Carlo Library for Lattice Models

A high-performance, modular C library designed for Monte Carlo simulations of classical statistical physics lattice models. The library balances high-level abstraction with low-level computational efficiency by utilizing macro-based code generation (C "templates"), contiguous memory layouts, and thread-level parallelization tailored for modern multi-core architectures.

---

## 1. Core Data Structures & Basic Functions

To maximize cache locality and maintain model-agnostic code, all spatial geometries are decoupled from the physical state.

### Core Data Structures

```c
// 1. Geometry of the lattice
typedef struct { 
  int num_sites;        // Total number of lattice sites (L^dim)
  int nNeighbours;      // Number of nearest neighbors per site (2 * dim)
  int *adjacencyList;   // Positions of neighbours in memory (size: num_sites * nNeighbours)
  int8_t *subLattice;   // Checkerboard sublattice assignments (0 for black, 1 for white)
} Lattice;

// 2. Thread-Safe Random Number Generator (PCG32 XSH RR)
typedef struct {
    uint64_t state;
    uint64_t inc;
} RNGState;

// 3. Simulation Control & Measurements
typedef struct {
    double temperature;         // Temperature T
    double beta;                // Inverse temperature \beta = 1 / (k_B * T)
    double energy;              // Total current energy
    double *magnetization;      // Pointer to current magnetization components
    long long total_steps;      // Monte Carlo sweeps completed
} SimulationState;

// 4. Discrete Model Look-Up Table
typedef struct {
    double *table;              // Precomputed exp(-\beta * i) values
    int size;                   // Table size (4 * dim + 1 for Ising model)
} LookUpTable;

// 5. Model-Specific Lattice Container (Ising Model)
typedef struct {
    Lattice *lattice;           // Pointer to underlying lattice geometry
    int8_t *spins;              // Spin array (-1 or +1 for each site)
} IsingLattice;
```

### Basic Utility Functions

* `Lattice *initiateLattice(int L, int dim)`: Allocates and precomputes the adjacency list for $D$-dimensional hypercubic lattices with periodic boundary conditions and checkerboard sub-lattice assignments.
* `void freeLattice(Lattice *lattice)`: Cleanly deallocates lattice topology structures.
* `void rng_init(RNGState *rng, uint64_t initstate, uint64_t initseq)`: Initializes PCG32 PRNG with thread-unique state and sequence increment.
* `uint32_t rng_next(RNGState *rng)` / `double rng_next_double(RNGState *rng)`: PCG32 pseudo-random number generator outputs in $[0, 2^{32}-1]$ or $[0, 1)$.
* `IsingLattice *initiateIsinglattice(int L, int dim)` / `void freeIsingLattice(IsingLattice *isingLattice)`: Allocates and frees Ising spin model containers and random initial spin configuration.
* `LookUpTable *build_lut_ising(int dim, double beta)` / `void free_lut_ising(LookUpTable *lut)`: Allocates and precomputes Metropolis acceptance probability lookup table of size $4 \times \text{dim} + 1$.
* `double calculateMagnetizationIsing(IsingLattice *lattice)` / `double calculateEnergyIsing(IsingLattice *lattice)`: Computes instantaneous magnetization per spin and total energy per spin for the Ising model.

---

### Cache & Memory Optimizations

To alleviate memory-bound bottlenecks without breaking the continuous graph topology required by non-local algorithms like Wolff, the library employs the following low-level memory strategies:

* **Contiguous Adjacency Array Lookups:**
  Spatial neighbor indices are stored contiguously in `int *adjacencyList` (stride of `nNeighbours`), allowing sequential memory accesses during lattice sweeps. Bypassing on-the-fly coordinate decoding ensures CPU hardware prefetching can stream neighbor indices efficiently.
  
* **Target Optimizations (Planned):**
  * *Direct Index Arithmetic:* Bypassing the `adjacencyList` entirely for regular hypercubic grids using direct offset arithmetic (`i + 1`, `i - L`) to eliminate indirect memory fetches.
  * *64-Byte Cache-Line Alignment:* Using `aligned_alloc(64, padded_size)` to align arrays like `int8_t *spins` to CPU cache line boundaries, eliminating cross-boundary split reads and enabling SIMD auto-vectorization.

---

## 2. Algorithm-Specific Architecture

### A. Metropolis-Hastings (Checkerboard Parallelized with OpenMP)

* **Data Structures:**
  * `LookUpTable`: A precalculated array for discrete models containing $e^{-\beta \Delta E}$ values to eliminate call costs to `exp()` in the inner loop.
* **Specific Functions & Macros:**
  * `DEFINE_METROPOLIS_SWEEP(FUNC_NAME, SPIN_TYPE, DELTA_E_FUNC, UPDATE_FUNC)`: A macro generating thread-parallel sweep functions using OpenMP (`_Pragma("omp parallel")`). Sweeps operate in two checkerboard passes per sweep: first updating all "black" sites (`subLattice[i] == 0`), then synchronizing threads, then updating all "white" sites (`subLattice[i] == 1`). Each thread uses an independent `RNGState` (`rngs[tid]`).
  * `static inline int ising_delta_e(...)` & `lut_get(lut, dE)`: Computes energy change $\Delta E$ and evaluates acceptance condition via LUT lookup or energy threshold ($dE \le 0$).

### B. Wolff Single-Cluster Algorithm

* **Data Structures:**
  * `ClusterBuffer`: Contains a dynamic array `int *stack` for Breadth-First / Depth-First search, and a `uint8_t *in_cluster` boolean map of size $N$ to track visited sites without re-allocating memory during updates.
* **Specific Functions & Macros:**
  * `void wolff_step(Lattice *lat, void *spins, SimulationState *state, RNGState *rng)`: Chooses a random seed, grows the cluster based on bond probability $P_{add} = 1 - \exp(-2 \beta J (\vec{S}_i \cdot \hat{n})(\vec{S}_j \cdot \hat{n}))$, and flips all cluster spins simultaneously.
  * *Note on Multi-threading:* Wolff uses replica-parallelism (running independent simulation chains on separate cores) rather than domain decomposition.

### C. Wang-Landau (Density of States)

* **Data Structures:**
  * `WangLandauDos`:
    * `double *ln_g`: Array storing $\ln g(E)$ for discrete energy bins.
    * `uint64_t *histogram`: Array storing the current energy histogram $H(E)$.
    * `double f`: Modification factor (starts at $e^1 \approx 2.71828$).
    * `double E_min, E_max, dE`: Energy bounds and bin spacing.
    * `int num_bins`: Number of energy bins.
* **Specific Functions & Macros:**
  * `int energy_to_bin(double E, double E_min, double dE)`: Fast inline mapping from system energy to array index.
  * `bool wl_check_flatness(WangLandauDos *wl, double threshold)`: Checks if all entries in $H(E)$ are within a given percentage of the average histogram height.
  * `void wl_reduce_f(WangLandauDos *wl)`: Updates $f \to \sqrt{f}$ and resets $H(E)$ to zero when a flat histogram is achieved.

---

## 3. Model Implementation Quirks & Optimizations

Different physics models demand distinct data representations and mathematical shortcuts:

### Ising Model ($S_i \in \{-1, +1\}$)
* **Memory Trick:** Use `int8_t` for each spin.
* **LUT Optimization:** For a $d$-dimensional hypercubic lattice ($z = 2d$), local energy change $\Delta E = 2 S_i \sum S_j$. For positive $\Delta E$, values take discrete integers up to $4d$. A precomputed `LookUpTable` of size $4 \text{dim} + 1$ stores $e^{-\beta \cdot i}$. Positive $\Delta E$ directly indexes `lut->table[dE]`, evaluating updates with zero transcendental floating-point arithmetic.

### Potts Model ($S_i \in \{0, 1, \dots, q-1\}$)
* **Memory Trick:** Use `uint8_t` for $q \le 256$.
* **Interaction Logic:** Interaction energy relies on the Kronecker delta: $E_{ij} = -J \delta(S_i, S_j)$.
* **LUT Optimization:** Similar to Ising, $\Delta E$ takes a discrete set of values proportional to changes in local neighbor matches. A tiny discrete lookup table is generated at initialization.

### XY Model ($\theta_i \in [0, 2\pi)$ or $\vec{S}_i \in \mathbb{R}^2$)
* **Spin Representation:** Store as `float` or `double` angles $\theta_i$, or 2D unit vectors $(x, y)$.
* **Metropolis Update:** Propose a uniform random shift $\theta_i' = \theta_i + \Delta \theta$, where $\Delta \theta \in [-\delta, +\delta]$.
* **Wolff Update Trick:** Select a random unit vector $\hat{n}$ in 2D. Project spins onto $\hat{n}$. The effective flip operation reflects the angle across the plane orthogonal to $\hat{n}$: $\theta_i \to 2\phi_{\hat{n}} - \theta_i - \pi$.

### Heisenberg Model ($\vec{S}_i \in S^2 \subset \mathbb{R}^3$)
* **Spin Representation:** Store as a contiguous struct `typedef struct { float x, y, z; } Vector3;`.
* **RNG Optimization:** Generate new trial spin directions uniformly on the sphere using Marsaglia’s method (rejecting points outside the unit disk to avoid expensive trigonometric calls).
* **Wolff Reflection Trick:** Pick a random 3D unit vector $\hat{n}$. The cluster reflection update for any spin $\vec{S}$ is:
  $$\vec{S}' = \vec{S} - 2(\vec{S} \cdot \hat{n})\hat{n}$$

---

## 4. Macro Template Strategy (Zero Abstraction Overhead)

To maintain compile-time optimization without duplicating code logic, algorithm loops are instantiated via C macros. Below is the OpenMP multi-threaded Metropolis sweep generator template:

```c
#define DEFINE_METROPOLIS_SWEEP(FUNC_NAME, SPIN_TYPE, DELTA_E_FUNC, UPDATE_FUNC)  \
void FUNC_NAME(Lattice *lat, SPIN_TYPE *spins, SimulationState *state,            \
               LookUpTable *lut, RNGState *rngs, int8_t parity) {                 \
    int z = lat->nNeighbours;                                                     \
    double sweep_dE = 0.0;                                                        \
                                                                                  \
    _Pragma("omp parallel")                                                       \
    {                                                                             \
        int tid = omp_get_thread_num();                                           \
        RNGState *local_rng = &rngs[tid]; /* Independent RNG per thread */        \
                                                                                  \
        _Pragma("omp for reduction(+:sweep_dE)")                                  \
        for (int i = 0; i < lat->num_sites; i++) {                                \
            if (lat->subLattice[i] != parity) continue;                           \
                                                                                  \
            SPIN_TYPE current_spin = spins[i];                                    \
            double dE = DELTA_E_FUNC(spins, lat->adjacencyList + i * z, z, current_spin); \
                                                                                  \
            if (dE <= 0 || rng_next_double(local_rng) < lut_get(lut, dE)) {       \
                spins[i] = UPDATE_FUNC(current_spin);                             \
                sweep_dE += dE;                                                   \
            }                                                                     \
        }                                                                         \
    }                                                                             \
    state->energy += sweep_dE;                                                    \
}
```

---

## 5. Development Roadmap

### Phase 1: Core Foundation & Benchmarking Setup
* [x] Build flat `Lattice` structure generator for $D$-dimensional hypercubic topologies (`initiateLattice`).
* [x] Implement high-performance, thread-safe PRNG module (`RNGState` using PCG32 XSH RR).
* [x] Implement baseline single-threaded & multi-threaded **Ising Model** with **Metropolis** updates.
* [ ] Build verification tools (compare exact analytical solutions for 2D Ising $T_c \approx 2.2691$).

### Phase 2: Performance & Parallelization
* [x] Implement **Checkerboard Domain Decomposition** for Metropolis sweeps.
* [x] Add OpenMP multi-threading support with per-thread RNGs and parallel reductions for checkerboard sweeps.
* [x] Implement **Look-Up Tables (LUT)** for discrete models (`build_lut_ising`) to eliminate transcendentals in inner loops.
* [ ] Profile and optimize cache performance (direct index arithmetic & 64-byte cache-line alignment).

### Phase 3: Model Expansion
* [x] Implement **$q$-state Potts Model** (using discrete integer updates and delta-functions in `potts.h` / `potts.c`).
* [ ] Implement **XY Model** (continuous angles, trigonometric/SIMD handling).
* [ ] Implement **Heisenberg Model** (3D vector math, Marsaglia sphere sampling).

### Phase 4: Cluster & Non-Boltzmann Algorithms
* [ ] Implement **Wolff Single-Cluster Algorithm** using thread-safe temporary arrays.
* [ ] Implement **Swendsen-Wang Multi-Cluster Algorithm** with parallel Union-Find logic.
* [ ] Implement **Wang-Landau Sampling** (flat histogram tracking, automatic modification factor reduction).
* [ ] Add **Replica Exchange Wang-Landau (REWL)** for multi-core energy window partitioning.

### Additional
* [ ] Add support for **anisotropic lattices**
