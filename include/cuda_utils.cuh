#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// CUDA Error Checking Macros
#define CHECK(call)                                                    \
{                                                                      \
    const cudaError_t error = call;                                    \
    if (error != cudaSuccess)                                          \
    {                                                                  \
        fprintf(stderr, "Error CUDA: %s:%d, ", __FILE__, __LINE__);   \
        fprintf(stderr, "code: %d, reason: %s\n", error,             \
                cudaGetErrorString(error));                            \
        exit(1);                                                       \
    }                                                                  \
}

#endif // CUDA_UTILS_CUH