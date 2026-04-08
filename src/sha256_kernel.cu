#include "../include/constants.cuh"
#include "../include/cuda_utils.cuh"

#define THREAD_PER_BLOCK 64

__constant__ __align__(128) unsigned int K[64];
__constant__ __align__(128) unsigned int H[8];

// device incorporates a custom implementation of strlen to calculate the length of the input word, which is necessary for padding and length encoding in SHA-256. This function iterates through the input string until it encounters a null terminator, counting the number of characters to determine the length of the input word.
__device__ int device_strlen(const unsigned char *str) {
    int len = 0;
    while (str[len] != '\0') {
        len++;
    }
    return len;
}

__forceinline__ __device__ unsigned int RotateRight(unsigned int x, unsigned int n){
    unsigned int numBits = sizeof(x) * 8; 
    n = n % numBits; 
    return (x >> n) | (x << (numBits - n));
}

__forceinline__ __device__ unsigned int Omega0(unsigned int x){
    return (RotateRight(x,7) ^ RotateRight(x,18) ^ (x >> 3));
}

__forceinline__ __device__ unsigned int Omega1(unsigned int x){
    return (RotateRight(x,17) ^ RotateRight(x,19) ^ (x >> 10));
}

__forceinline__ __device__ unsigned int Omega2(unsigned int x){
    return (RotateRight(x,6) ^ RotateRight(x,11) ^ RotateRight(x,25));
}

__forceinline__ __device__ unsigned int Omega3(unsigned int x){
    return (RotateRight(x,2) ^ RotateRight(x,13) ^ RotateRight(x,22));
}

__forceinline__ __device__ unsigned int ConditionalChoiche(unsigned int x, unsigned int y, unsigned int z){
   return ((x & y) ^ ((~x) & z));
}

__forceinline__ __device__ unsigned int Majority(unsigned int x, unsigned int y, unsigned int z) {
    return ((x & y) ^ (x & z) ^ (y & z));
}

//__restrict__ tells the compiler that an array pointer is not aliased.
//that is, there are no other pointers pointing to the same memory area, allowing for better optimization and performance.
__global__ void sha256(const void* __restrict__ input, void * __restrict__ hash, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;  // If the thread exceeds the data size, do nothing.

    // 64 bytes per input + padding
    __shared__ __align__(128) unsigned char shared_input[THREAD_PER_BLOCK * ALIGNED_WIDTH];
    
    int stride = 128;  // Increase stride between threads to reduce bank conflicts
    int warp_idx = threadIdx.x / WARP_SIZE;
    int thread_idx = threadIdx.x % WARP_SIZE;

    // Pre-loading in shared memory (uso coalescente per performance)
    #pragma unroll(16)
    for (int i = 0; i < ALIGNED_WIDTH / sizeof(uint); i++) {
        int global_offset = (idx * ALIGNED_WIDTH) + i * sizeof(uint);
        //if (global_offset < n * 64) {
            int shared_offset = warp_idx * (stride * ALIGNED_WIDTH / 4) + i * stride + thread_idx * sizeof(uint);
            *((uint*)(shared_input + shared_offset)) = *((uint*)((unsigned char*)input + global_offset));
       // }
    }

    unsigned int abh[8];
    unsigned int temp1, temp2;
    unsigned int W[64];
    unsigned long long dimensione;

    // Calculate the length of the input word using the device strlen function, which is necessary for padding and length encoding in SHA-256
    int len = device_strlen(((const unsigned char*)input + idx * ALIGNED_WIDTH));
    //if (len > 56) return;  // SHA-256 can only handle messages up to 55 bytes (448 bits) before padding, so if the length exceeds this, we can skip processing or handle it as needed.

    // Adding byte of padding (0x80)
    int div = len / 4;
    int offset = len - div * 4;

    // Calculate the placeholder value for the 0x80 byte, which needs to be shifted to the correct position based on the length of the input word.
    // Since each word has a different length and therefore each 0x80 went to a different location in the shared memory
    // causing a warp divergence as the number of 0x00s following the 0x80 changes based on the len
    // in the case where i = div (outside the loop) we avoid an if and use a mask using shift and bitwise operations
    //pIn order to improve warp effinciency
    uint placeholder = 0x80 << ((offset)* 8);

    // Mask to preserve previously written data
    // Not necessary, it works without it, but it can be useful to ensure that we don't accidentally overwrite data if there are any issues with the shared memory access patterns. In this case, since we are only writing to the specific location for the 0x80 byte and the subsequent bytes will be set to 0, we can safely omit the mask.
    //uint mask = 0xFFFFFFFF >> ((4 - offset) * 8);
    
    //a bitwise OR is done between the 4 bytes where 0x80 and the placeholder value are to be placed
    /**((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + div * stride]) =
        *((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + div * stride]) | placeholder;*/
        *((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + div * stride]) |= placeholder;


    //Remaining bytes after the 0x80 byte should be set to 0, but since we are using a placeholder that already has the 0x80 byte in the correct position, we can simply set the subsequent bytes to 0 without needing to worry about the specific position of the 0x80 byte. This simplifies the code and avoids potential issues with calculating the exact position of the 0x80 byte for each input word.
    //#pragma unroll better to comment it, since the number of iterations is not fixed and can vary based on the length of the input word, which can lead to inefficient execution if the unroll factor is not chosen correctly. In this case, a simple loop without unrolling is more appropriate to handle the variable number of iterations needed to set the remaining bytes to 0 after the 0x80 byte.
    for (int i = div+1; i < 14; i++) {
        *((unsigned int*) &shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + i * stride]) = 0;
    }

    // Message length (long)
    dimensione = (unsigned long long) len * 8ULL;
    *((uint*)&shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + 14 * stride]) = __byte_perm((dimensione >> 32) & 0xFFFFFFFF, 0, 0x0123);
    *((uint*)&shared_input[warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + 15 * stride]) = __byte_perm(dimensione & 0xFFFFFFFF, 0, 0x0123);

    // H Initialization 
    #pragma unroll(8)
    for (int i = 0; i < 8; i++) {
        abh[i] = H[i];
    }

    // Loading the first 16 words of W from the shared memory, with proper handling of endianness. Each thread will load its corresponding 64-byte block into the first 16 words of W, which are then used in the SHA-256 compression function. The use of __byte_perm allows for efficient byte reordering to handle the endianness conversion required by the SHA-256 algorithm.
    #pragma unroll(16)
    for (int i = 0; i < 16; i++) {
        int shared_offset = warp_idx * (stride * ALIGNED_WIDTH / 4) + thread_idx * sizeof(uint) + i * stride;
        /*W[i] = ((unsigned int)shared_input[shared_offset] << 24) |
               ((unsigned int)shared_input[shared_offset + 1] << 16) |
               ((unsigned int)shared_input[shared_offset + 2] << 8) |
               ((unsigned int)shared_input[shared_offset + 3]);*/
        //Instead we leverage the __byte_perm intrinsic to efficiently reorder the bytes in a single operation, which is much faster than manually shifting and combining bytes, especially when processing large amounts of data in parallel on the GPU.
        //Need to handle the little Endian to Big Endian conversion, since the input data is in little Endian format and SHA-256 operates on big Endian data, we need to reorder the bytes when loading them into W. The __byte_perm intrinsic allows us to efficiently perform this byte reordering in a single operation, which is crucial for achieving good performance on the GPU.
        W[i] =  __byte_perm(*((uint*)&shared_input[shared_offset]), 0, 0x0123);
    }

    // Calculating the remaining 48 words of W 
    #pragma unroll(48)
    for (int i = 16; i < 64; i++) {
        W[i] = Omega1(W[i - 2]) + W[i - 7] + Omega0(W[i - 15]) + W[i - 16];
    }

    // Compression phase
    #pragma unroll(64)
    for (int i = 0; i < 64; i++) {
        temp1 = abh[7] + Omega2(abh[4]) + ConditionalChoiche(abh[e], abh[f], abh[g]) + K[i] + W[i];
        temp2 = Omega3(abh[a]) + Majority(abh[a], abh[b], abh[c]);
        abh[h] = abh[g];
        abh[g] = abh[f];
        abh[f] = abh[e];
        abh[e] = abh[d] + temp1;
        abh[d] = abh[c];
        abh[c] = abh[b];
        abh[b] = abh[a];
        abh[a] = temp1 + temp2;
    }

    // Hash writing
    #pragma unroll(8)
    for (int i = 0; i < 8; i++) {
        abh[i] += H[i];
        /*hash[idx * 32 + i * 4] = (abh[i] >> 24) & 0xFF;
        hash[idx * 32 + i * 4 + 1] = (abh[i] >> 16) & 0xFF;
        hash[idx * 32 + i * 4 + 2] = (abh[i] >> 8) & 0xFF;
        hash[idx * 32 + i * 4 + 3] = abh[i] & 0xFF;*/
        //Again we can use __byte_perm to efficiently reorder the bytes when writing the final hash output, ensuring that the output is in the correct big Endian format required by SHA-256. This allows us to write the hash output in a single operation per word, improving performance and reducing code complexity.
        *((uint*)((unsigned char*)hash+idx * 32 + i * 4)) = __byte_perm(abh[i] & 0xFFFFFFFF, 0, 0x0123);
    }
}

void initConstants() {
    unsigned int hostH[8] =  {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    unsigned int hostK[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
        0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
        0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    };

    CHECK(cudaMemcpyToSymbol(K, hostK, 64 * sizeof(unsigned int)));
    CHECK(cudaMemcpyToSymbol(H, hostH, 8 * sizeof(unsigned int)));
}

extern "C" void run_sha256_kernel(unsigned char* input, int num_words) {
    unsigned char *d_input;
    unsigned char *d_hash;

    initConstants();

    // Device Memory Allocation
    CHECK(cudaMalloc((void **)&d_input, num_words * ALIGNED_WIDTH * sizeof(unsigned char)));
    CHECK(cudaMalloc((void **)&d_hash, num_words * 32 * sizeof(unsigned char)));

    // Transferring Data from Host -> Device
    CHECK(cudaMemcpy(d_input, input, num_words * ALIGNED_WIDTH * sizeof(unsigned char), cudaMemcpyHostToDevice));

    // Parameters for Kernel Launch, for the final version, you can experiment with different values for THREAD_PER_BLOCK to find the optimal configuration for your GPU
    int gridDim = (num_words + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
    size_t shared_mem_size = THREAD_PER_BLOCK * ALIGNED_WIDTH;

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    cudaEvent_t startC, stopC;
    CHECK(cudaEventCreate(&startC));
    CHECK(cudaEventCreate(&stopC));

    CHECK(cudaEventRecord(startC, stream));

    // Kernel Launch
    sha256<<<gridDim, THREAD_PER_BLOCK, shared_mem_size, stream>>>(d_input, d_hash, num_words);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(stopC, stream));
    CHECK(cudaEventSynchronize(stopC));

    float kernel_time = 0;
    CHECK(cudaEventElapsedTime(&kernel_time, startC, stopC));
    printf("[CUDA] Real Time spent on CUDA Kernel: %f ms\n", kernel_time);

    // Retrieving Results (commented by default for benchmarking, uncomment to print the hashes, but be aware that it can significantly affect performance due to the large amount of data being transferred back to the host)
    /*
    unsigned char (*hash)[32] = (unsigned char (*)[32]) malloc(num_words * 32);
    CHECK(cudaMemcpy(hash, d_hash, num_words * 32, cudaMemcpyDeviceToHost));
    free(hash);
    */

    cudaStreamDestroy(stream);
    CHECK(cudaFree(d_input));
    CHECK(cudaFree(d_hash));
}