#include "../../include/constants.cuh"
#include "../../include/cuda_utils.cuh"

// EXPERIMENTAL: Thread block size reduced to 32 (1 Warp) to maximize shared memory capacity per SM on high-end GPUs
#define THREAD_PER_BLOCK 32

__constant__ __align__(128) unsigned int K[64];
__constant__ __align__(128) unsigned int H[8];

__device__ int device_strlen(const unsigned char *str) {
    int len = 0; while (str[len] != '\0') { len++; } return len;
}

__forceinline__ __device__ unsigned int RotateRight(unsigned int x, unsigned int n) {
    unsigned int numBits = sizeof(x) * 8; n = n % numBits; return (x >> n) | (x << (numBits - n));
}
__forceinline__ __device__ unsigned int Omega0(unsigned int x) { return (RotateRight(x,7) ^ RotateRight(x,18) ^ (x >> 3)); }
__forceinline__ __device__ unsigned int Omega1(unsigned int x) { return (RotateRight(x,17) ^ RotateRight(x,19) ^ (x >> 10)); }
__forceinline__ __device__ unsigned int Omega2(unsigned int x) { return (RotateRight(x,6) ^ RotateRight(x,11) ^ RotateRight(x,25)); }
__forceinline__ __device__ unsigned int Omega3(unsigned int x) { return (RotateRight(x,2) ^ RotateRight(x,13) ^ RotateRight(x,22)); }
__forceinline__ __device__ unsigned int ConditionalChoiche(unsigned int x, unsigned int y, unsigned int z) { return ((x & y) ^ ((~x) & z)); }
__forceinline__ __device__ unsigned int Majority(unsigned int x, unsigned int y, unsigned int z) { return ((x & y) ^ (x & z) ^ (y & z)); }

// Experimental Kernel: Focuses on massive datasets where shared memory is pushed to the hardware limits
__global__ void sha256_experimental(const void* __restrict__ input, void * __restrict__ hash, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ __align__(128) unsigned char shared_input[THREAD_PER_BLOCK * ALIGNED_WIDTH];
    
    int stride = 128;  
    int warp_idx = threadIdx.x / WARP_SIZE;
    int thread_idx = threadIdx.x % WARP_SIZE;

    // Fast loading using fully coalesced patterns
    #pragma unroll(16)
    for (int i = 0; i < ALIGNED_WIDTH / sizeof(uint); i++) {
        int global_offset = (idx * ALIGNED_WIDTH) + i * sizeof(uint);
        int shared_offset = warp_idx * (stride * ALIGNED_WIDTH / 4) + i * stride + thread_idx * sizeof(uint);
        *((uint*)(shared_input + shared_offset)) = *((uint*)((unsigned char*)input + global_offset));
    }

    unsigned int abh[8];
    unsigned int temp1, temp2, W[64];
    unsigned long long dimensione;

    int len = device_strlen(((const unsigned char*)input + idx * ALIGNED_WIDTH));
    int div = len / 4;
    int offset = len - div * 4;

    uint placeholder = 0x80 << ((offset)* 8);
    *((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + div * stride]) |= placeholder;

    for (int i = div+1; i < 14; i++) {
        *((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + i * stride]) = 0;
    }

    dimensione = (unsigned long long) len * 8ULL;
    *((uint*)&shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + 14 * stride]) = __byte_perm((dimensione >> 32) & 0xFFFFFFFF, 0, 0x0123);
    *((uint*)&shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + 15 * stride]) = __byte_perm(dimensione & 0xFFFFFFFF, 0, 0x0123);

    #pragma unroll(8)
    for (int i = 0; i < 8; i++) abh[i] = H[i];

    // Hardware-level endianness intrinsic (__byte_perm)
    #pragma unroll(16)
    for (int i = 0; i < 16; i++) {
        int shared_offset = warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + i * stride;
        W[i] =  __byte_perm(*((uint*)&shared_input[shared_offset]), 0, 0x0123);
    }

    #pragma unroll(48)
    for (int i = 16; i < 64; i++) {
        W[i] = Omega1(W[i - 2]) + W[i - 7] + Omega0(W[i - 15]) + W[i - 16];
    }

    #pragma unroll(64)
    for (int i = 0; i < 64; i++) {
        temp1 = abh[7] + Omega2(abh[4]) + ConditionalChoiche(abh[e], abh[f], abh[g]) + K[i] + W[i];
        temp2 = Omega3(abh[a]) + Majority(abh[a], abh[b], abh[c]);
        abh[h] = abh[g]; abh[g] = abh[f]; abh[f] = abh[e];
        abh[e] = abh[d] + temp1; abh[d] = abh[c]; abh[c] = abh[b]; abh[b] = abh[a];
        abh[a] = temp1 + temp2;
    }

    #pragma unroll(8)
    for (int i = 0; i < 8; i++) {
        abh[i] += H[i];
        *((uint*)((unsigned char*)hash+idx * 32 + i * 4)) = __byte_perm(abh[i] & 0xFFFFFFFF, 0, 0x0123);
    }
}

void initConstants() {
    // ... [Stessa implementazione per H e K] ...
    unsigned int hostH[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned int hostK[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    };
    CHECK(cudaMemcpyToSymbol(K, hostK, 64 * sizeof(unsigned int)));
    CHECK(cudaMemcpyToSymbol(H, hostH, 8 * sizeof(unsigned int)));
}

extern "C" void run_sha256_kernel(unsigned char* input, int num_words) {
    initConstants();
    unsigned char *d_input, *d_hash;
    CHECK(cudaMalloc((void **)&d_input, num_words * ALIGNED_WIDTH * sizeof(unsigned char)));
    CHECK(cudaMalloc((void **)&d_hash, num_words * 32 * sizeof(unsigned char)));
    CHECK(cudaMemcpy(d_input, input, num_words * ALIGNED_WIDTH * sizeof(unsigned char), cudaMemcpyHostToDevice));

    int gridDim = (num_words + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    cudaEvent_t startC, stopC;
    CHECK(cudaEventCreate(&startC));
    CHECK(cudaEventCreate(&stopC));

    CHECK(cudaEventRecord(startC, stream));

    sha256_experimental<<<gridDim, THREAD_PER_BLOCK>>>(d_input, d_hash, num_words);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(stopC, stream));
    CHECK(cudaEventSynchronize(stopC));

    float kernel_time = 0;
    CHECK(cudaEventElapsedTime(&kernel_time, startC, stopC));
    printf("[CUDA] Real Time spent on CUDA Kernel: %f ms\n", kernel_time);

    CHECK(cudaFree(d_input)); CHECK(cudaFree(d_hash));
}