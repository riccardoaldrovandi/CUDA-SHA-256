#pragma GCC target("sse4.2")
#include "../include/constants.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <smmintrin.h>
#include <emmintrin.h>
#include <stdint.h>
#include <string.h>

/*
    ===============================
     1) SHA CONSTANTS & DEFINITIONS
    ===============================
*/

// Initial H values
static const uint32_t H0[8] = {
    0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
};

static const uint32_t K_scalar[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

/*
    ==========================================================
     2) DECLARATIONS FOR SSE2 (4-WAY) SHA-256 VERSION
    ==========================================================
*/

static __m128i Kvec[64]__attribute__((aligned(16)));

// These two functions are used respectively to:
// load 32 bits into a buffer in big endian and store them
static inline uint32_t load32_be(const unsigned char *p) {
    return (uint32_t)p[0] << 24 |
           (uint32_t)p[1] << 16 |
           (uint32_t)p[2] <<  8 |
           (uint32_t)p[3] <<  0;
}
static inline void store32_be(unsigned char *p, uint32_t w) {
    p[0] = (unsigned char)(w >> 24);
    p[1] = (unsigned char)(w >> 16);
    p[2] = (unsigned char)(w >>  8);
    p[3] = (unsigned char)(w >>  0);
}

// Rotations and shifts
static inline __m128i rotate_right_32(__m128i x, int n) {
    return _mm_or_si128(_mm_srli_epi32(x, n), _mm_slli_epi32(x, 32 - n));
}

// Small sigmas
static inline __m128i small_sigma0(__m128i x) {
    return _mm_xor_si128(
        _mm_xor_si128(rotate_right_32(x, 7), rotate_right_32(x, 18)),
        _mm_srli_epi32(x, 3)
    );
}
static inline __m128i small_sigma1(__m128i x) {
    return _mm_xor_si128(
        _mm_xor_si128(rotate_right_32(x, 17), rotate_right_32(x, 19)),
        _mm_srli_epi32(x, 10)
    );
}

// Big sigmas
static inline __m128i big_sigma0(__m128i x) {
    return _mm_xor_si128(
        _mm_xor_si128(rotate_right_32(x, 2), rotate_right_32(x, 13)),
        rotate_right_32(x, 22)
    );
}
static inline __m128i big_sigma1(__m128i x) {
    return _mm_xor_si128(
        _mm_xor_si128(rotate_right_32(x, 6), rotate_right_32(x, 11)),
        rotate_right_32(x, 25)
    );
}

// Ch, Maj
static inline __m128i Ch(__m128i x, __m128i y, __m128i z) {
    return _mm_xor_si128(_mm_and_si128(x, y), _mm_andnot_si128(x, z));
}
static inline __m128i Maj(__m128i x, __m128i y, __m128i z) {
    return _mm_xor_si128(_mm_xor_si128(_mm_and_si128(x, y), _mm_and_si128(x, z)), _mm_and_si128(y, z));
}

/*
   =============================================================
    3) COMPRESSION FUNCTION (4 BLOCKS): 4-WAY SHA
   =============================================================
*/
static void sha256_compress4_sse(uint32_t state[4][8],
                                 const unsigned char block[4][64])
{
    __m128i W[64] __attribute__((aligned(16)));

    // 1) Load the initial 16 words
    for (int i = 0; i < 16; i++) {
        uint32_t w0 = load32_be(&block[0][4*i]);
        uint32_t w1 = load32_be(&block[1][4*i]);
        uint32_t w2 = load32_be(&block[2][4*i]);
        uint32_t w3 = load32_be(&block[3][4*i]);
        W[i] = _mm_setr_epi32(w0, w1, w2, w3);
    }

    // Expand W[16..63]
    for (int i = 16; i < 64; i++) {
        __m128i t1 = _mm_add_epi32(small_sigma1(W[i-2]), W[i-7]);
        __m128i t2 = _mm_add_epi32(small_sigma0(W[i-15]), W[i-16]);
        W[i] = _mm_add_epi32(t1, t2);
    }

    __m128i a = _mm_setr_epi32(state[0][0], state[1][0], state[2][0], state[3][0]);
    __m128i b = _mm_setr_epi32(state[0][1], state[1][1], state[2][1], state[3][1]);
    __m128i c = _mm_setr_epi32(state[0][2], state[1][2], state[2][2], state[3][2]);
    __m128i d = _mm_setr_epi32(state[0][3], state[1][3], state[2][3], state[3][3]);
    __m128i e = _mm_setr_epi32(state[0][4], state[1][4], state[2][4], state[3][4]);
    __m128i f = _mm_setr_epi32(state[0][5], state[1][5], state[2][5], state[3][5]);
    __m128i g = _mm_setr_epi32(state[0][6], state[1][6], state[2][6], state[3][6]);
    __m128i h = _mm_setr_epi32(state[0][7], state[1][7], state[2][7], state[3][7]);
    
    // 4) 64 rounds
    for (int i = 0; i < 64; i++) {
        __m128i t1 = _mm_add_epi32(
                        _mm_add_epi32(
                            _mm_add_epi32(h, big_sigma1(e)),
                            Ch(e, f, g)
                        ),
                        _mm_add_epi32(Kvec[i], W[i])
                     );
        __m128i t2 = _mm_add_epi32(big_sigma0(a), Maj(a, b, c));

        // Rotate registers
        __m128i new_h = g;
        __m128i new_g = f;
        __m128i new_f = e;
        __m128i new_e = _mm_add_epi32(d, t1);
        __m128i new_d = c;
        __m128i new_c = b;
        __m128i new_b = a;
        __m128i new_a = _mm_add_epi32(t1, t2);

        a = new_a; b = new_b; c = new_c; d = new_d;
        e = new_e; f = new_f; g = new_g; h = new_h;
    }

    // 5) Add (a..h) to state
    for (int lane = 0; lane < 4; lane++) {
        state[lane][0] += _mm_extract_epi32(a, lane);
        state[lane][1] += _mm_extract_epi32(b, lane);
        state[lane][2] += _mm_extract_epi32(c, lane);
        state[lane][3] += _mm_extract_epi32(d, lane);
        state[lane][4] += _mm_extract_epi32(e, lane);
        state[lane][5] += _mm_extract_epi32(f, lane);
        state[lane][6] += _mm_extract_epi32(g, lane);
        state[lane][7] += _mm_extract_epi32(h, lane);
    }
}

/*
   =========================================================
    4) MAIN FUNCTION: SHA-256 OF 4 MESSAGES IN SSE2
   =========================================================
*/

static void init_constants_sse(void) {
    for (int i = 0; i < 64; i++) {
        Kvec[i] = _mm_set1_epi32(K_scalar[i]);
    }
}

void sha256_4way_sse(const unsigned char *input[4],
                     size_t len[4],
                     unsigned char output[4][32])
{
    // State (a,b,c,d,e,f,g,h) for the 4 messages (32-bit integers)
    // Adding align slows down performance here
    uint32_t state[4][8];
    for (int m = 0; m < 4; m++) {
        for (int i = 0; i < 8; i++) {
            state[m][i] = H0[i];
        }
    }

    // Prepare padded buffers for the 4 messages
    unsigned char *buf[4] = { NULL, NULL, NULL, NULL };
    size_t pad_len[4];
    size_t num_blocks[4];
    size_t max_blocks = 0;

    for (int m = 0; m < 4; m++) {
        // 1 for 0x80, 8 for length: it's the total length in bytes 
        // (1 is the byte after the msg, 8 is the length of the msg itself - 64 bits)
        size_t total_len = len[m] + 1 + 8; 
        
        // Round to a multiple of 64, the minimum block size must be 512 bits (according to SHA-256 rules)
        pad_len[m] = ((total_len + 63)/64)*64; 
        num_blocks[m] = pad_len[m]/64;
        
        if (num_blocks[m] > max_blocks) {
            max_blocks = num_blocks[m];
        }

        // Allocates enough memory to hold total bytes, initialized to 0, to simplify padding
        buf[m] = (unsigned char*)calloc(1, pad_len[m]);
        if (!buf[m]) return;
        
        // Copy input
        memcpy(buf[m], input[m], len[m]);
        
        // 0x80 Byte
        buf[m][len[m]] = 0x80;

        // Length in bits (big-endian) in the last 8 bytes
        uint64_t bit_len = ((uint64_t)len[m]) * 8ULL;

        // Add the message length in big-endian
        store32_be(&buf[m][pad_len[m] - 8], (uint32_t)(bit_len >> 32));
        store32_be(&buf[m][pad_len[m] - 4], (uint32_t)(bit_len & 0xffffffffULL));
    }

    // 3) Process the blocks in parallel
    for (size_t b = 0; b < max_blocks; b++) {
        unsigned char block4[4][64] __attribute__((aligned(16)));
        for (int m = 0; m < 4; m++) {
            if (b < num_blocks[m]) {
                memcpy(block4[m], &buf[m][b*64], 64);
            } else {
                memset(block4[m], 0, 64);
            }
        }
        sha256_compress4_sse(state, block4);
    }

    // 4) Free the buffers
    for (int m = 0; m < 4; m++) {
        free(buf[m]);
    }

    // 5) Copy result to output (big-endian)
    for (int m = 0; m < 4; m++) {
        for (int i = 0; i < 8; i++) {
            store32_be(&output[m][4*i], state[m][i]);
        }
    }
}

/*
   =======================================================
    5) WRAPPER: PROCESS ALL LINES, COMPUTING 4-WAY
   =======================================================
*/

// Siccome il main() si trova in C++, dobbiamo usare extern "C"
#ifdef __cplusplus
extern "C" {
#endif

void run_sha256_kernel(unsigned char* input, int num_words) {
    // Initialize SSE constants
    init_constants_sse();

    // Process words in groups of 4
    for (size_t idx = 0; idx < num_words; idx += 4) {
        
        // Prepare a batch of 4 inputs
        const unsigned char *batch_input[4];
        size_t lens[4];
        unsigned char digest[4][32];

        // Gather up to 4 lines
        for (int i = 0; i < 4; i++) {
            if (idx + i < num_words) {
                // L'array input è 1D, calcoliamo l'offset corretto usando ALIGNED_WIDTH
                batch_input[i] = &input[(idx + i) * ALIGNED_WIDTH];
                lens[i] = strnlen((const char *)&input[(idx + i) * ALIGNED_WIDTH], MAX_WORD_LENGTH);
            } else {
                batch_input[i] = (const unsigned char *)"";
                lens[i] = 0;
            }
        }

        // SHA-256 computation for the batch
        sha256_4way_sse(batch_input, lens, digest);
        
        // (Opzionale per debug)
        /*
        for (int i = 0; i < 4; i++) {
            if (idx + i < num_words) {
                printf("Word: \"%s\"\nSHA-256: ", batch_input[i]);
                for (int j = 0; j < 32; j++) {
                    printf("%02x", digest[i][j]);
                }
                printf("\n");
            }
        }
        */
    }
}

#ifdef __cplusplus
}
#endif