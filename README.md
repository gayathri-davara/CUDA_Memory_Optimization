\# Experiment 6: CUDA Memory Optimization



\## Aim

To study the effect of global memory access patterns on GPU performance by comparing uncoalesced and coalesced matrix transpose operations and evaluating naive matrix multiplication.



\## Hardware and Software

\- GPU: NVIDIA GeForce RTX 5060 Ti

\- Compute Capability: 12.0

\- CUDA Toolkit: 13.4

\- Compiler: NVCC

\- Architecture: sm\_120



\## Experiments

1\. Uncoalesced Matrix Transpose

2\. Coalesced Matrix Transpose using Shared Memory

3\. Naive Matrix Multiplication



\## Matrix Dimensions

\- Transpose: 4096 x 4096

\- Matrix Multiplication: 1024 x 1024



\## Results



Three independent execution runs were performed.



| Metric | Run 1 | Run 2 | Run 3 |

|---|---:|---:|---:|

| Uncoalesced Transpose (ms) | 0.791 | 0.791 | 0.790 |

| Coalesced Transpose (ms) | 0.415 | 0.411 | 0.415 |

| Speedup | 1.91x | 1.92x | 1.91x |

| Naive Matmul (ms) | 1.460 | 1.360 | 1.410 |

| Naive Matmul (GFLOPS) | 1470.4 | 1579.1 | 1522.7 |



All three operations passed correctness verification in all runs.



\## Conclusion

The coalesced matrix transpose achieved approximately 1.91x speedup over the uncoalesced transpose. This demonstrates the performance benefit of coalesced global memory access and shared-memory tiling in CUDA.



The naive matrix multiplication also executed successfully and passed CPU result verification.



\## Project Files

\- `exp6.cu` - CUDA source code

\- `results/experiment\_results.csv` - Results from three runs

\- `screenshots/` - Experiment screenshots

