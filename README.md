# monte-carlo-statistical-physics
# Technical Architecture & Roadmap: C Monte Carlo Library for Lattice Models

A high-performance, modular C library designed for Monte Carlo simulations of classical statistical physics lattice models. The library balances high-level abstraction with low-level computational efficiency by utilizing macro-based code generation (C "templates"), contiguous memory layouts, and thread-level parallelization tailored for modern multi-core architectures.

---

## 1. Core Data Structures & Basic Functions

To maximize cache locality and maintain model-agnostic code, all spatial geometries are decoupled from the physical state.

### Core Data Structures

```c
// Geometry of the lattice
typedef struct { 
  int num_sites; // could be changed to account for anisotropic lattices
  int nNeighbours;
  int *adjacencyList; // this records the positions of the neighbours in the lattice
  int8_t *subLattice; // has to be added for parallelization 
} Lattice;// 2. Thread-Safe Random Number Generator
typedef struct {
    uint64_t state;
    uint64_t inc;
} RNGState;                      // Fast PRNG (e.g., PCG32 or xoshiro256**)

// 3. Simulation Control & Measurements
typedef struct {
    double temperature;         // Temperature T
    double beta;                // Inverse temperature \beta = 1 / (k_B * T)
    double energy;              // Total current energy
    double magnetization[3];    // Total current magnetization vector (up to 3D)
    long long total_steps;      // Monte Carlo sweeps completed
} SimulationState;
```

### Basic Utility Functions

* `Lattice *initiateLattice(int L, int dim)`: Allocates and precomputes the adjacency list (with periodic boundary conditions) and checkerboard sub-lattice assignments.
* `void lattice_free(Lattice *lat)`: Cleanly deallocates topology structures.
* `uint32_t rng_next(RNGState *rng)` / `double rng_next_double(RNGState *rng)`: Fast, inlineable pseudo-random number generator outputs in $[0, 1)$.
* `void measure_observables(...)`: Accumulates energy, energy squared, magnetization, and magnetic susceptibility.

---

### Cache & Memory Optimizations

To alleviate memory-bound bottlenecks without breaking the continuous graph topology required by non-local algorithms like Wolff, the library employs the following low-level memory strategies:

* **Direct Index Arithmetic (Zero-Pointer Lookups):**
  For regular grid topologies, relying on the generic `int *adjacencyList`[span_0](start_span)[span_0](end_span)[span_1](start_span)[span_1](end_span) requires a two-step indirect memory fetch. The CPU must first fetch the neighbor's index from RAM, and then use that index to fetch the actual spin value, which frequently triggers L1/L2 cache misses. By bypassing the adjacency list and calculating direct relative memory offsets (e.g., `i + 1`, `i - L`), the CPU's hardware prefetcher can effortlessly stream the memory into the L1 cache before the inner loop even requests it.
  
* **64-Byte Cache-Line Alignment:**
  Standard `malloc` allocations[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span) do not guarantee that memory chunks align neatly with hardware cache boundaries. By allocating arrays like `int8_t *spins`[span_4](start_span)[span_4](end_span) using `aligned_alloc(64, padded_size)`, the library ensures that spin data perfectly maps to the 64-byte hardware cache lines of modern processors. This eliminates expensive cross-boundary split reads, maximizes byte density (loading exactly 64 spins per cache fetch), and safely enables SIMD auto-vectorization for sequential operations.
## 2. Algorithm-Specific Architecture

### A. Metropolis-Hastings (Checkerboard Parallelized)

* **Data Structures:**
  * `LookUpTable`: A precalculated array for discrete models containing $e^{-\beta \Delta E}$ values to eliminate call costs to `exp()` in the inner loop.
* **Specific Functions & Macros:**
  * `SWEEP_METROPOLIS_CHECKERBOARD(spin_type, update_macro)`: A macro loop that runs two passes per sweep: first updating all "black" sites ($sublattice[i] == 0$), then synchronizing threads, then updating all "white" sites ($sublattice[i] == 1$).
  * `bool metropolis_accept(double delta_E, double beta, RNGState *rng, LookUpTable *lut)`: Evaluates acceptance condition via LUT or fallback exponential function.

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
* **LUT Optimization:** For a 2D square lattice ($z = 4$), the local energy sum $\sum S_j \in \{-4, -2, 0, 2, 4\}$. Thus, $\Delta E$ can only take 5 discrete values. Precompute $e^{-\beta \Delta E}$ into a fixed array of size 5. The inner loop evaluates updates with zero floating-point arithmetic.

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

To maintain compile-time optimization without duplicating code logic, algorithm loops are instantiated via C macros.

```c
// Example design pattern for a macro-generated Metropolis sweep
#define DEFINE_METROPOLIS_SWEEP(FUNC_NAME, SPIN_TYPE, DELTA_E_FUNC, UPDATE_FUNC) \
void FUNC_NAME(Lattice *lat, SPIN_TYPE *spins, SimulationState *state,           \
               LookUpTable *lut, RNGState *rng, int parity) {                    \
    int z = lat->coord_num;                                                       \
    for (int i = 0; i < lat->num_sites; i++) {                                    \
        if (lat->sublattice[i] != parity) continue;                               \
        SPIN_TYPE current_spin = spins[i];                                        \
        double dE = DELTA_E_FUNC(spins, lat->neighbors + i * z, z, current_spin); \
        if (dE <= 0 || rng_next_double(rng) < lut_get(lut, dE)) {                 \
            spins[i] = UPDATE_FUNC(current_spin);                                 \
            state->energy += dE;                                                  \
        }                                                                         \
    }                                                                             \
}
```

---

## 5. Development Roadmap

### Phase 1: Core Foundation & Benchmarking Setup
* [x] Build flat `Lattice` structure generator for 1D and 2D Square topologies.
* [x] Implement high-performance, thread-safe PRNG module (`RNGState`).
* [x] Implement baseline sequential single-threaded **Ising Model** with **Metropolis** updates.
* [ ] Build verification tools (compare exact analytical solutions for 2D Ising $T_c \approx 2.2691$).

### Phase 2: Performance & Parallelization
* [x] Implement **Checkerboard Domain Decomposition** for Metropolis.
* [x] Add OpenMP / Pthreads multi-threading support for checkerboard sweeps.
* [x] Implement **Look-Up Tables (LUT)** for discrete models to eliminate transcendentals in inner loops.
* [ ] Profile and optimize cache performance (L1/L2 cache hit optimization for vector registers).

### Phase 3: Model Expansion
* [ ] Implement **$q$-state Potts Model** (using discrete integer updates and delta-functions).
* [ ] Implement **XY Model** (continuous angles, trigonometric/SIMD handling).
* [ ] Implement **Heisenberg Model** (3D vector math, Marsaglia sphere sampling).

### Phase 4: Cluster & Non-Boltzmann Algorithms
* [ ] Implement **Wolff Single-Cluster Algorithm** using thread-safe temporary arrays.
* [ ] Implement **Swendsen-Wang Multi-Cluster Algorithm** with parallel Union-Find logic.
* [ ] Implement **Wang-Landau Sampling** (flat histogram tracking, automatic modification factor reduction).
* [ ] Add **Replica Exchange Wang-Landau (REWL)** for multi-core energy window partitioning.

### Additional
* [ ] Add support for **anisotropic lattices** 
