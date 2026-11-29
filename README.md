# Parallel matrix-vector product with MPI: rows or columns?

An experimental performance study of the parallel matrix-vector product `w = A·v` in C and MPI, comparing **row-block** and **column-block** distributions on a hybrid 24-core CPU (Intel Core Ultra 9 275HX: 8 performance + 16 efficiency cores).

The main finding: **moving the data costs as much as computing with it**. The theoretical model predicts an almost ideal Speed Up for both strategies. Once the distribution of the matrix is included in the measured time, the row strategy reaches a Speed Up of about 3 with 16 processes, and the column strategy never beats the sequential program.

![Row-block and column-block strategies](figures/strategies.png)

## Key results

| | Result |
|---|---|
| Strategy I (rows), N = 6400, 16 processes | relative Speed Up **3.05 ± 0.04** (efficiency 0.19); **2.66** against the sequential program |
| Strategy II (columns), N = 6400 | relative Speed Up ≤ **1.7**; absolute Speed Up ≤ 0.69 (never beats the sequential code) |
| Sequential vs. binary-tree sum of the partial vectors | same result within the error (the tree saves ~0.04 ms out of ~70 ms) |
| Effective serial fraction (Karp–Flatt), N = 6400 | **≈ 0.3** (rows) and **0.55–0.65** (columns) |
| Best size | N = 1600: the matrix (20 MB) fits in the shared L3 cache, S₈ = 3.54 |
| Small matrices (N ≤ 400) | parallel is slower than serial: S₁₆ = 0.07 with N = 100 |
| Sequential time per operation | doubles from L2 cache (2.8·10⁻¹⁰ s) to main memory (5.7·10⁻¹⁰ s): memory-bound |

![Comparison for N = 6400](figures/comparison_N6400.png)

## The two strategies

| Strategy | Each process receives | It computes | Final step |
|---|---|---|---|
| **I. Row blocks** | m/p rows of A and the whole v | complete components of w | `MPI_Gatherv`, no sum |
| **II. Column blocks** | n/p columns of A and its piece of v | a partial vector of length m | sum of the p partial vectors: **sequential** in P0 (p − 1 steps) or **binary tree** (log₂ p steps) |

The two ways of adding the partial vectors reuse the reduction strategies of the companion project [parallel-sum-mpi](https://github.com/GRPL04/parallel-sum-mpi).

## Why the Speed Up is far from ideal

- **The distribution is a serial part.** Each element of A is used for only two operations, but first P0 has to send it to the process that uses it. That is about `mn` numbers sent by a single process, the same order as the whole computation, and it does not shrink as `p` grows. By Amdahl's law it limits the Speed Up to about 1/e ≈ 3.3 for rows.
- **Columns pay twice.** C stores matrices row by row, so P0 has to reorder A into contiguous column blocks before scattering them. That is another serial pass over the whole matrix, which is why strategy II takes twice as long even with one process.
- **Memory, not arithmetic.** The product reads each element once, so it is limited by memory bandwidth. Performance peaks when the matrix fits in cache (N = 1600) and drops when all processes compete for main memory.
- **Heterogeneous cores and fixed costs.** With 16 processes at least 8 run on slower E-cores, and with small matrices the collective operations cost more than the product itself.

| Speed Up vs. matrix size | Sequential program: memory effect |
|---|---|
| ![Speed Up vs size](figures/speedup_vs_size.png) | ![Sequential](figures/sequential_memory.png) |

## Relevance to machine learning

Every dense layer of a neural network is a matrix-vector (or matrix-matrix) product, and generating each token of a language model requires matrix-vector products with all the weights.

- **Tensor parallelism.** Splitting a weight matrix across GPUs (as in Megatron-LM) works one of two ways. Either each GPU gets a piece of the output, which is gathered (strategy I), or each gets partial results that must be summed with an *all-reduce* (strategy II).
- **Memory-bound.** LLM inference is limited by memory bandwidth, just like the measurements here. This is why AI hardware relies on HBM and why models are quantised.
- **Distribute once.** Real systems keep the weights resident on each device and move only the activations, avoiding the cost that dominates this study.

## Repository structure

```
src/        sequential program, strategy I (rows), strategy II (columns) with sequential and tree sum
data/       spreadsheet with every measurement, Speed Up, efficiency, errors and charts
docs/       5-page summary (EN and ES) and the full technical report
figures/    main plots
```

Each program comes in two versions:

- `*.c` asks for `m` and `n` from the keyboard (rectangular matrices allowed) and measures once. For m, n < 11 it prints A, the local blocks and w.
- `*_Multiple.c` runs automatically through N = m = n = 100, 200, …, 6400. It does a warm-up run, repeats each measurement 3 times and prints tab-separated rows ready to paste into a spreadsheet.

## Build and run

Requires an MPI implementation (tested with OpenMPI on Ubuntu/WSL).

```bash
# sequential reference
gcc -O2 -o seq src/MatrixVectorProduct_Seq.c
./seq

# strategy I (rows): asks for m and n
mpicc -O2 -o rows src/MatrixVectorProduct_StrategyI.c
mpirun -np 4 ./rows

# strategy II (columns) with binary-tree sum, all sizes, for p = 1, 2, 4, 8, 16
mpicc -O2 -o cols_tree src/MatrixVectorProduct_StrategyII_BinTreeSum_Multiple.c
for p in 1 2 4 8 16; do mpirun -np $p ./cols_tree; done
```

All programs use the same deterministic data and print `w[0]`, so results can be checked against the sequential version. Strategy II works with `m ≠ n` and with `n` not divisible by `p`. The largest size needs about 1 GB of free RAM.

## Methodology

- The **whole** parallel algorithm is timed, including the distribution of A and v (`MPI_Bcast`, `MPI_Scatterv`), the reordering into column blocks and the gathering or sum of the result. The timer runs between two `MPI_Barrier` calls, and the time is the maximum over all processes.
- 7 sizes × 5 values of p × 3 repetitions × 3 versions, plus the sequential program; the error is the standard deviation, propagated to `Sp` and `Ep`.
- Both the **relative** (`T1` of the same program) and the **absolute** (sequential program) Speed Up are reported. They are compared with the operation-count model `Ts = m(2n − 1)·t_calc`, with `t_calc` fitted to the sequential times.

## Context

Carried out for the course *Calcolo Numerico II* (Numerical Computing II) at the Università degli Studi di Salerno, 2026.

**Author:** Gonzalo Rodríguez Peláez
