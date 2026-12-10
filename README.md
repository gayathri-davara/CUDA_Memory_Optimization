# Experiment 6: CUDA Memory Optimization

**Memory Systems and Synchronization | CUDA Programming Lab**

An experimental study of GPU global-memory access patterns using CUDA, comparing uncoalesced and coalesced matrix transpose implementations and evaluating the performance of naive matrix multiplication.

---

## 1. Overview

This experiment investigates how global-memory access patterns influence GPU kernel performance. It demonstrates the impact of memory coalescing and shared-memory usage through a matrix transpose operation, followed by a performance evaluation of naive matrix multiplication.

The experiment focuses on three CUDA kernels:

1. **Uncoalesced Matrix Transpose:** Performs a direct transpose using global-memory accesses, resulting in strided writes.
2. **Coalesced Matrix Transpose:** Uses shared memory to reorganize data and achieve coalesced global-memory reads and writes.
3. **Naive Matrix Multiplication:** Computes each output element independently using a sequential accumulation loop.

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

Each CUDA thread copies one matrix element to its transposed position. Although global-memory reads are contiguous across neighboring threads, writes are separated by a stride equal to the matrix dimension.

This access pattern results in inefficient global-memory transactions because neighboring threads access widely separated output addresses.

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

This provides a baseline for understanding the performance limitations of matrix multiplication without shared-memory optimization.

## 4. Experimental Configuration

| Experiment | Matrix Dimensions |
|---|---:|
| Uncoalesced Transpose | 4096 × 4096 |
| Coalesced Transpose | 4096 × 4096 |
| Naive Matrix Multiplication | 1024 × 1024 |

### Performance Measurement Methodology

- CUDA events were used to measure GPU kernel execution time.
- Warm-up kernel launches were performed before timing.
- Transpose kernels were executed repeatedly, and average execution times were calculated.
- Matrix multiplication was also measured over repeated executions.
- GPU outputs were checked against CPU reference calculations.
- Three independent execution runs were performed for result comparison.

## 5. Experimental Results

### 5.1 Detailed Performance Results

The following table presents the measured execution times, effective memory bandwidth, transpose speedup, and matrix multiplication performance across three independent runs.

| Run | Uncoalesced Time (ms) | Uncoalesced Bandwidth (GB/s) | Coalesced Time (ms) | Coalesced Bandwidth (GB/s) | Transpose Speedup | Naive Matmul Time (ms) | Naive Matmul (GFLOPS) | Verification |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 0.791 | 169.6 | 0.415 | 323.4 | 1.91× | 1.460 | 1470.4 | PASS |
| 2 | 0.791 | 169.7 | 0.411 | 326.2 | 1.92× | 1.360 | 1579.1 | PASS |
| 3 | 0.790 | 169.8 | 0.415 | 323.7 | 1.91× | 1.410 | 1522.7 | PASS |

### 5.2 Performance Summary

| Metric | Observed Results |
|---|---:|
| Uncoalesced Bandwidth | 169.6–169.8 GB/s |
| Coalesced Bandwidth | 323.4–326.2 GB/s |
| Transpose Speedup | 1.91×–1.92× |
| Naive Matmul Performance | 1470.4–1579.1 GFLOPS |
| Correctness Verification | All runs PASS |

### 5.3 Correctness Verification

All three CUDA operations passed correctness verification in all three execution runs.

| Operation | Verification |
|---|---|
| Uncoalesced Matrix Transpose | PASS |
| Coalesced Matrix Transpose | PASS |
| Naive Matrix Multiplication | PASS |

The transpose outputs were checked against the expected transposed matrix. Matrix multiplication results were verified against a CPU reference using sampled output elements.

## 6. Experimental Evidence

The following screenshots document the CUDA environment setup, successful compilation, and execution results across three independent runs.

### 6.1 CUDA Environment

![CUDA environment](screenshots/01_cuda_environment.png)

### 6.2 Compilation Success

![Compilation success](screenshots/02_compilation_success.png)

### 6.3 Execution Results – Run 1

![Execution Run 1](screenshots/03_Execution_Run1.png)

### 6.4 Execution Results – Run 2

![Execution Run 2](screenshots/04_Execution_Run2.png)

### 6.5 Execution Results – Run 3

![Execution Run 3](screenshots/05_Execution_Run3.png)

## 7. Performance Analysis

### 7.1 Impact of Memory Coalescing

The coalesced matrix transpose consistently outperformed the uncoalesced implementation.

The measured speedup ranged from **1.91× to 1.92×**. The coalesced implementation also achieved approximately twice the effective memory bandwidth of the uncoalesced implementation.

In the uncoalesced implementation, neighboring threads perform strided global-memory writes. This increases the number of memory transactions required.

The coalesced implementation uses shared memory to reorganize the data, allowing both global-memory reads and writes to follow more efficient access patterns.

### 7.2 Role of Shared Memory and Padding

Shared memory acts as an intermediate storage area that allows threads to reorganize matrix elements before writing them to global memory.

The extra column in the `[32][33]` shared-memory tile helps reduce bank conflicts during transposed accesses.

### 7.3 Naive Matrix Multiplication

The naive matrix multiplication successfully executed and achieved approximately **1470–1579 GFLOPS** across the three runs.

However, the implementation does not explicitly reuse data through shared memory. Repeated global-memory accesses remain a limitation.

A tiled matrix multiplication implementation using shared memory could improve data reuse and reduce global-memory traffic.

## 8. Compilation and Execution

### Prerequisites

- NVIDIA GPU with a compatible driver.
- NVIDIA CUDA Toolkit.
- NVCC compiler.
- Visual Studio C++ Build Tools on Windows.

Check the GPU and CUDA compiler:

```bash
nvidia-smi
nvcc --version
```

### Compile

For the NVIDIA GeForce RTX 5060 Ti:

```bash
nvcc -O2 -arch=sm_120 -o exp6.exe exp6.cu
```

### Run with Default Matrix Dimensions

```bash
exp6.exe
```

Default dimensions:

- Transpose: 4096 × 4096
- Matrix multiplication: 1024 × 1024

### Run with Custom Dimensions

```bash
exp6.exe 2048 512
```

The first argument specifies the transpose matrix dimension, and the second specifies the matrix multiplication dimension.

## 9. Repository Structure

```text
CUDA_Memory_Optimization/
│
├── exp6.cu
├── README.md
├── .gitignore
│
├── results/
│   └── experiment_results.csv
│
└── screenshots/
    ├── 01_cuda_environment.png
    ├── 02_compilation_success.png
    ├── 03_Execution_Run1.png
    ├── 04_Execution_Run2.png
    └── 05_Execution_Run3.png
```

## 10. Key Concepts Demonstrated

- Global-memory coalescing
- Strided memory access
- CUDA shared memory
- Shared-memory bank conflicts and padding
- Two-dimensional CUDA grids and thread blocks
- Thread synchronization
- CUDA event-based performance measurement
- Matrix transpose and matrix multiplication
- GPU performance analysis
- CPU-reference correctness verification

## 11. Conclusion

This experiment demonstrates that GPU performance depends not only on the amount of data being processed but also on how threads access global memory.

The coalesced matrix transpose achieved approximately **1.91× speedup** over the uncoalesced implementation through shared-memory tiling and more efficient global-memory access patterns. It also achieved substantially higher effective memory bandwidth.

The naive matrix multiplication provided a baseline for evaluating matrix computation without explicit shared-memory data reuse and successfully passed CPU-reference verification.

Overall, the experiment highlights the importance of memory coalescing, shared-memory organization, synchronization, and accurate GPU execution-time measurement in CUDA programming.

---

**Experiment 6 | CUDA Memory Optimization**  
*Memory Systems and Synchronization Lab*
