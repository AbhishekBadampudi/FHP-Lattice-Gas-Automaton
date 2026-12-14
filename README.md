# FHP Lattice Gas Automaton in C++, MPI and CUDA

A 2D flow around a cylinder, simulated with the FHP lattice gas model (Frisch, Hasslacher and Pomeau, 1986).
The model does not solve the Navier-Stokes equations directly. Particles move and collide on a hexagonal lattice,
and the flow appears when their velocities are averaged.

The same model is written three times:

| File | Version |
|---|---|
| `FHP_serial.cpp` | C++, one thread |
| `FHP_MPI.cpp` | C++ with MPI, domain decomposition |
| `FHP_cuda.cu` | CUDA, one GPU |
| `FHP_visualize.ipynb` | Python notebook for plots and animations |

## Model

- Grid: 300 x 100 cells, 6 directions per cell, at most one particle per direction
- Each time step has two parts: **collision** (particles in a cell change direction) and **streaming** (particles move to the next cell)
- Collision rules: head-on pairs, symmetric triples, head-on pairs with a third particle, and 4 particles (a head-on pair of holes)
- Boundaries: periodic in x, slip walls at the top and bottom, no-slip cylinder (radius 20 cells) in the middle
- The flow starts to the right and has no driving force, so it slows down over time

## Parallel versions

**MPI.** The grid is split into vertical strips, one per process. Before each streaming step, every process exchanges its
edge columns with its two neighbours (`MPI_Isend`/`MPI_Irecv`, with an MPI data type for a cell). The edge columns also
contain the cell type, so a particle can bounce off the cylinder when the cylinder lies in the neighbour's strip.

**CUDA.** One thread handles one cell. Each time step runs three kernels: collision, clearing the target grid, and streaming.
Clearing is a separate kernel because `__syncthreads()` only waits for the threads of one block. Streaming uses `atomicAdd`,
and every cell has its own `cuRAND` random number generator.

## Build and run

```bash
g++ -O3 -std=c++17 FHP_serial.cpp -o fhp_serial
./fhp_serial

mpicxx -O3 -std=c++17 FHP_MPI.cpp -o fhp_mpi
mpirun -np 4 ./fhp_mpi

nvcc -O3 -std=c++17 FHP_cuda.cu -o fhp_cuda
./fhp_cuda
```

Each program runs 2001 steps and writes a CSV file to `output/` every 50 steps. To plot the results, choose the version at the
top of `FHP_visualize.ipynb` (needs pandas, numpy and matplotlib).

## Checks

- **Particle number:** it stays exactly constant in all three versions, tested with 1, 2, 3, 4, 7 and 8 MPI processes.
- **MPI against serial:** with one process, the MPI version writes the same data as the serial version.
- **Mean flow:** the mean velocity falls from about 0.20 to about 0.11 in all versions. The runs are not identical, because the
  random numbers differ.

## Run time

Whole program, including start-up and writing 41 time steps to disk. Median of five runs on an Intel Core i5-12600KF and an
NVIDIA RTX 5070:

| Version | Time (s) | Against serial |
|---|---|---|
| Serial | 2.01 | 1.0 |
| MPI, 1 process | 2.64 | 0.8 |
| MPI, 2 processes | 1.61 | 1.2 |
| MPI, 4 processes | 1.07 | 1.9 |
| MPI, 6 processes | 0.91 | 2.2 |
| CUDA | 0.70 | 2.9 |

The grid is small (30,000 cells), so start-up, communication and file output take a large part of the time.

## References

1. U. Frisch, B. Hasslacher, Y. Pomeau (1986). Lattice-gas automata for the Navier-Stokes equation. *Physical Review Letters* 56(14), 1505.
2. D. A. Wolf-Gladrow. *Lattice-Gas Cellular Automata and Lattice Boltzmann Models.* Springer.

## Author

Abhishek Badampudi, M.Sc. student in Computer Simulation in Science, Bergische Universität Wuppertal.
Written for Lab Course II (winter 2023/24). Thanks to Dr. T. Korzec, Dr. J. A. Urrea Niño and Piyush Kumar, M.Sc., for their guidance.
