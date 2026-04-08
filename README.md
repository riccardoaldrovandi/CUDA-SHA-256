# ⚡ High-Performance CUDA SHA-256 Dictionary Hasher

> **Note:** This repository is a meticulously refactored version of an original academic/personal project. It has been reorganized to showcase a modular architecture, advanced CUDA memory management, hardware-level CPU/GPU optimizations, and progressive performance benchmarking.

## 📌 Overview
This project implements a highly optimized **SHA-256 hashing engine** in C/C++ and CUDA. Designed to process massive dictionary files (millions of words), it systematically eliminates bottlenecks at every level: from disk I/O to Host-to-Device transfers, all the way to warp-level GPU execution.

The repository includes the baseline scalar CPU version, an SSE4.2 SIMD-optimized version, and the evolutionary steps of the CUDA kernels culminating in a highly warp-optimized implementation.

## 🚀 Key Performance Optimizations

This project goes beyond a naive GPU porting, applying deep hardware-aware optimizations:

### 1. Host-Side I/O Parallelization (`mmap` + OpenMP)
File I/O is often the biggest bottleneck in hashing applications. Instead of using standard `fscanf`, the Host reads the dictionary using memory-mapped files (`mmap`). The parsing of the text file into memory chunks is parallelized using **OpenMP** threads. Furthermore, the memory is allocated and aligned to 64-byte blocks to perfectly match the chunk size expected by the SHA-256 algorithm and ensure perfectly coalesced memory access for the GPU.

### 2. Advanced CUDA Memory Hierarchy
* **Constant Memory:** The SHA-256 constants (`K` and `H` arrays) are mapped to `__constant__` memory (`__align__(128)`), ensuring ultra-fast broadcast reads across warps.
* **Coalesced Memory Access:** Global memory reads are structured to ensure coalesced access patterns, maximizing the memory bandwidth when moving data to `__shared__` Memory.

### 3. Warp Efficiency & Branch Divergence Mitigation
* **Branchless Padding:** Data padding is handled using bitwise shifts (e.g., `placeholder = 0x80 << ((offset)* 8)`) to strictly avoid `if/else` conditions, completely eliminating warp divergence during the padding phase.
* **Intrinsic Instructions:** Implemented `__byte_perm` intrinsic functions to efficiently handle Little/Big Endianness conversions natively at the hardware level, saving valuable clock cycles during loading and writing phases.

### 4. CPU SIMD Vectorization (SSE4.2)
Includes a 4-way parallel SHA-256 implementation utilizing Intel SSE4.2 intrinsic instructions (`_mm_add_epi32`, `_mm_xor_si128`, etc.) to process four words concurrently on a single CPU thread.

## 📂 Project Architecture

```text
CUDA-SHA256-Cracker/
├── src/
│   ├── main.cpp                  # Entry point, timer orchestrator
│   ├── file_reader.cpp           # I/O logic (mmap + OpenMP)
│   ├── sha256_scalar.c           # Baseline CPU implementation
│   ├── sha256_simd.c             # CPU implementation using SSE4.2 intrinsics
│   ├── sha256_kernel.cu          # Final highly-optimized CUDA kernel
│   └── optimization_history/     # Previous iterations for benchmarking
│       ├── sha256_naive.cu
│       ├── sha256_v1_tecnica.cu
│       ├── sha256_v2_tecnica.cu
│       └── sha256_experimental.cu
├── include/
│   ├── constants.cuh             # Shared macros and definitions
│   ├── cuda_utils.cuh            # CUDA error checking macros
│   └── file_reader.h             # I/O headers
├── Makefile                      # Automated build system
└── README.md
└── most_used_passwords.txt       # Example for quick benchmarking
```

## 📊 The Optimization Journey

To demonstrate the profiling and optimization process, the `optimization_history` folder contains the incremental improvements made to the kernel:

1. **`sha256_naive.cu`**: Basic implementation using only Global Memory.
2. **`sha256_v1_tecnica.cu` / `v2.cu`**: Progressive introduction of Shared Memory, memory coalescing, and loop unrolling.
3. **`sha256_kernel.cu`**: The final version achieving maximum occupancy and the lowest *Warp Cycles Per Executed Instruction*.
4. **`sha256_experimental.cu`**: An experimental kernel designed for high-end GPUs, maximizing Shared Memory usage per SM (ideal for massive datasets >10M words but reduces occupancy on lower-tier hardware).

## 🔬 Professional Performance Profiling

While the source code includes basic CUDA event timers (`cudaEvent_t`) and standard C++ chronometers for quick execution benchmarks, relying solely on execution time is insufficient for a comprehensive HPC performance analysis.

To accurately measure the true performance of these implementations, it is highly recommended to profile the executables using NVIDIA's professional toolkit:
* **NVIDIA Nsight Systems (`nsys`):** Use this to analyze system-wide execution, PCIe Host-to-Device transfer bottlenecks, and OpenMP multi-threading synchronization.
* **NVIDIA Nsight Compute (`ncu`):** Use this to introspect micro-architectural kernel metrics such as *Achieved Occupancy*, *Memory Bandwidth Utilization*, *Shared Memory Bank Conflicts*, and *Warp Divergence*.

## 🛠️ How to Build & Run

### Prerequisites
* NVIDIA GPU (Compute Capability 7.0+ recommended, e.g., Volta/Turing/Ampere)
* CUDA Toolkit (`nvcc`)
* GCC with OpenMP and SSE4.2 support

### Compilation
The project utilizes a `Makefile` to generate standalone executables for each version, dynamically linking them to the core I/O system.

To compile all targets at once, simply run:
```bash
make all
```

This will generate the following executables:
* `sha256_best` (Final Optimized GPU Version)
* `sha256_simd` (4-Way SSE4.2 CPU Version)
* `sha256_cpu` (Baseline Scalar CPU Version)
* `sha256_naive`, `sha256_v1`, `sha256_v2`, `sha256_exp` (Historical GPU Benchmarks)

### Execution
Run any of the generated executables by passing your dictionary file as an argument:

```bash
./sha256_best most_used_passwords.txt
./sha256_simd most_used_passwords.txt
```
*(Note: A valid dictionary file must contain one word per line, with a maximum length of 55 characters per word).*
