#include "../include/constants.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifndef a
    #define a 0
    #define b 1
    #define c 2
    #define d 3
    #define e 4
    #define f 5
    #define g 6
    #define h 7
#endif

// ... poi continua con gli array H e K ...

/*
    ===============================
     1) SHA CONSTANTS & DEFINITIONS
    ===============================
*/

const unsigned int H[8] = {
    0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
};

const unsigned int K[64] = {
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

unsigned int RotateRight(unsigned int x, unsigned int n){
    unsigned int numBits = sizeof(x) * 8; // Number of bits in the unsigned int type
    n = n % numBits; // Ensures that n does not exceed the number of bits
    return (x >> n) | (x << (numBits - n));
}

unsigned int Omega0(unsigned int x){
    return (RotateRight(x,7) ^ RotateRight(x,18) ^ (x >> 3));
}

unsigned int Omega1(unsigned int x){
    return (RotateRight(x,17) ^ RotateRight(x,19) ^ (x >> 10));
}

unsigned int Omega2(unsigned int x){
    return (RotateRight(x,6) ^ RotateRight(x,11) ^ RotateRight(x,25));
}

unsigned int Omega3(unsigned int x){
    return (RotateRight(x,2) ^ RotateRight(x,13) ^ RotateRight(x,22));
}

unsigned int ConditionalChoiche ( unsigned int x, unsigned int y, unsigned int z){
   return ( (x & y) ^ ((~x) & z) );
}

unsigned int Majority ( unsigned int x, unsigned int y, unsigned int z) {
    return ( (x & y) ^ (x & z) ^ (y & z) );
}


/*
   =======================================================
    2) ORIGINAL SCALAR SHA-256 FUNCTION
   =======================================================
*/

unsigned char * sha256(unsigned char *input, int n){
    unsigned char padding[64];
    unsigned int W[64];
    unsigned int abh[8];
    unsigned int X[8];
    unsigned char *hash; // final result array (n * 32 bytes)
    int cont = 0;

    hash = (unsigned char *) malloc(sizeof(unsigned char) * 32 * n);

    for(int j = 0 ; j < n ; j++){

        for( int i = 0 ; i < 8 ; i++ )
            abh[i] = H[i];

        unsigned int temp1,temp2;
        int len=strlen((const char*)input+j*(MAX_WORD_LENGTH+1));
        if(len>56){
            perror("Password troppo lunga, max 56 caratteri");
            exit(1);
        }
        //Phase 1: Tokenization and Padding
        int differenza = 56 - len;
        long dimensione = (long) len * 8;
        for ( int i = 0 ; i < len ; i++){
            padding[i] = input[j*(MAX_WORD_LENGTH+1)+i];
        }
        if ( differenza > 0 ){
            padding[len] = 0x80;
            for( int i = len +1 ; i < 56 ; i++ )
                padding[i] = 0x00;
        }
        padding[56] = (dimensione >> 56) & 0xFF;
        padding[57] = (dimensione >> 48) & 0xFF;
        padding[58] = (dimensione >> 40) & 0xFF;
        padding[59] = (dimensione >> 32) & 0xFF;
        padding[60] = (dimensione >> 24) & 0xFF;
        padding[61] = (dimensione >> 16) & 0xFF;
        padding[62] = (dimensione >> 8) & 0xFF;
        padding[63] = dimensione & 0xFF;

        //Phase 2: Expansion
        for ( int i = 0 ; i < 64 ; i++ ){
            if(i < 16){
                W[i] = ((padding[i*4] << 24) | (padding[(i*4)+1] << 16) | (padding[(i*4)+2] << 8) | padding[(i*4)+3] );
            }
            else{
                W[i] = Omega1(W[i-2])+ W[i-7] + Omega0(W[i-15])+ W[i-16];
            }
        }

        //Phase 3: Compression
        for ( int i = 0 ; i < 64 ; i++){
            temp1 = abh[h] + Omega2(abh[e]) + ConditionalChoiche(abh[e],abh[f],abh[g]) +K[i] +W[i];
            temp2 = Omega3(abh[a]) + Majority(abh[a],abh[b],abh[c]);
            abh[h]= abh[g];
            abh[g]= abh[f];
            abh[f]= abh[e];
            abh[e]= abh[d] + temp1;
            abh[d]= abh[c];
            abh[c]= abh[b];
            abh[b]= abh[a];
            abh[a]= temp1 + temp2;
        }
        
        //Phase 4: Finalization
        for( int i = 0 ; i < 8 ; i++ ){
            X[i] = H[i] + abh[i];
            hash[(cont*32) + i*4] = (X[i] >> 24) & 0xFF;
            hash[(cont*32) + (i*4) + 1] = (X[i] >> 16) & 0xFF;
            hash[(cont*32) + (i*4) + 2] = (X[i] >> 8) & 0xFF;
            hash[(cont*32) + (i*4) + 3] = X[i] & 0xFF;
        }
        cont++;
    }

    return hash;
}


/*
   =======================================================
    3) WRAPPER FOR MODULAR EXECUTION
   =======================================================
*/

// Since main() is in C++, we need to use extern "C"
#ifdef __cplusplus
extern "C" {
#endif

void run_sha256_kernel(unsigned char* input, int num_words) {
    
    // Calls original CPU scalar function
    unsigned char* hashes = sha256(input, num_words);
    
    if(hashes != NULL) {
        
        // (Optional Debug Print)
        
        for(int j = 0; j < 5; j++) { // prints the first 5 words
            for(int i = 0; i < 32; i++) {
                printf("%02x", hashes[j * 32 + i]);
            }
            printf("\n");
        }
        
        
        // Free the memory allocated by your sha256 function
        free(hashes); 
    }
}

#ifdef __cplusplus
}
#endif