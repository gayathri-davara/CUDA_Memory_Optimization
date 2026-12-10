# Experiment 6: CUDA Memory Optimization

**Memory Systems and Synchronization | CUDA Programming Lab**

An experimental study of GPU global-memory access patterns using CUDA, comparing uncoalesced and coalesced matrix transpose implementations and evaluating the performance of naive matrix multiplication.

## 1. Overview

This experiment investigates how global-memory access patterns influence GPU kernel performance. It demonstrates the impact of memory coalescing and shared-memory usage through a matrix transpose operation, followed by a performance evaluation of naive matrix multiplication.

The experiment focuses on three CUDA kernels:

- **Uncoalesced Matrix Transpose:** Performs a direct transpose using global-memory accesses, resulting in strided writes.
- **Coalesced Matrix Transpose:** Uses shared memory to reorganize data and achieve coalesced global-memory reads and writes.
- **Naive Matrix Multiplication:** Computes each output element independently using a sequential accumulation loop.

## 2. Hardware and Software Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Compute Capability | 12.0 |
| CUDA Toolkit | 13.4 |
| Compiler | NVIDIA NVCC |
| GPU Architecture | `sm_120` |
| Programming Language | CUDA C/C++ |

## 3. Implementation Details

### 3.1 Uncoalesced Matrix Transpose

Each CUDA thread copies one matrix element to its transposed position. Although global-memory reads are contiguous across neighboring threads, writes are separated by a stride of the matrix dimension.

This access pattern results in inefficient global-memory transactions.

### 3.2 Coalesced Matrix Transpose

The optimized transpose uses a shared-memory tile to reorganize matrix elements before writing them to global memory.

Key implementation details:

- Loads matrix elements into shared memory using coalesced reads.
- Uses thread synchronization with `__syncthreads()`.
- Transposes the tile before writing the output.
- Uses a padded shared-memory tile of dimensions `[32][33]` to reduce shared-memory bank conflicts.

### 3.3 Naive Matrix Multiplication

The naive matrix multiplication kernel assigns one CUDA thread to each output element.

Each thread calculates the dot product of one row of matrix A and one column of matrix B using a sequential loop. The implementation does not use shared-memory tiling or explicit data reuse.

## 4. Experimental Configuration

| Experiment | Matrix Dimensions |
|---|---:|
| Uncoalesced Transpose | 4096 × 4096 |
| Coalesced Transpose | 4096 × 4096 |
| Naive Matrix Multiplication | 1024 × 1024 |

CUDA events were used for GPU execution-time measurement. Warm-up launches and repeated executions were used to reduce initialization overhead and measurement variability.

Three independent execution runs were performed.

## 5. Experimental Results

### 5.1 Execution-Time Comparison

| Metric | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Uncoalesced Transpose (ms) | 0.791 | 0.791 | 0.790 |
| Coalesced Transpose (ms) | 0.415 | 0.411 | 0.415 |
| Transpose Speedup | 1.91× | 1.92× | 1.91× |
| Naive Matmul (ms) | 1.460 | 1.360 | 1.410 |
| Naive Matmul (GFLOPS) | 1470.4 | 1579.1 | 1522.7 |

### 5.2 Correctness Verification

All three CUDA operations passed correctness verification in all three execution runs.

- Uncoalesced transpose: **PASS**
- Coalesced transpose: **PASS**
- Naive matrix multiplication: **PASS**

The transpose outputs were checked against the expected transposed matrix. Matrix multiplication results were verified against a CPU reference using sampled output elements.

## 6. Performance Analysis

The coalesced matrix transpose consistently outperformed the uncoalesced implementation.

The measured speedup ranged from **1.91× to 1.92×**, demonstrating the performance advantage of coalesced global-memory access.

The shared-memory tile allows the kernel to reorganize data so that both global-memory reads and writes follow more efficient access patterns. Padding the shared-memory tile also helps reduce bank conflicts.

The naive matrix multiplication successfully executed and achieved approximately 1470–1579 GFLOPS across the three runs. However, because the implementation does not explicitly reuse data through shared memory, repeated global-memory accesses remain a limitation.

## 7. Conclusion

This experiment demonstrates that GPU performance depends not only on the amount of data being processed but also on how threads access global memory.

The coalesced matrix transpose achieved approximately **1.91× speedup** over the uncoalesced implementation by using shared-memory tiling and more efficient global-memory access patterns.

The naive matrix multiplication provided a baseline for evaluating matrix computation without explicit shared-memory data reuse.

Overall, the experiment highlights the importance of memory coalescing, shared-memory organization, synchronization, and accurate GPU execution-time measurement in CUDA programming.

## 8. Repository Structure

```text
Experiment6_CUDA_Memory_Optimization/
│
├── exp6.cu
├── README.md
├── results/
│   └── experiment_results.csv
│
├── screenshots/
│   ├── ...
│
└── .gitignore
```

## 9. Compilation and Execution

Ensure that the NVIDIA CUDA Toolkit and a compatible NVIDIA GPU driver are installed.

Check the environment:

```bash
nvidia-smi
nvcc --version
```

Compile the CUDA source:

```bash
nvcc -O2 -arch=sm_120 -o exp6.exe exp6.cu
```

Run with the default matrix dimensions:

```bash
exp6.exe
```

Run with custom dimensions:

```bash
exp6.exe 2048 512
```

The two command-line arguments specify the transpose and matrix multiplication dimensions, respectively.

## 10. Key Concepts Demonstrated

- Global-memory coalescing
- Strided memory access
- CUDA shared memory
- Shared-memory bank conflicts and padding
- Two-dimensional CUDA grids and thread blocks
- Thread synchronization
- CUDA event-based performance measurement
- Matrix transpose and matrix multiplication
- GPU performance analysis and correctness verification
