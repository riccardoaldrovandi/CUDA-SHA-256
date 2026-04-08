#ifndef CONSTANTS_CUH
#define CONSTANTS_CUH

// Configuration Constants
#define MAX_WORD_LENGTH 56
#define ALIGNED_WIDTH 64
#define WARP_SIZE 32

// Indices for the SHA-256 registers
#ifdef __CUDACC__
    #define a 0
    #define b 1
    #define c 2
    #define d 3
    #define e 4
    #define f 5
    #define g 6
    #define h 7
#endif

#endif // CONSTANTS_CUH