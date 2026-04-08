#include <iostream>
#include <chrono>
#include "../include/file_reader.h"

// Generic declaration for the function that will run the CUDA kernel, or scalar implementation (defined in a .cu or .c file)
extern "C" void run_sha256_kernel(unsigned char* input, int num_words);

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <dictionary.txt>\n";
        return 1;
    }

    const char* filename = argv[1];
    int num_words = 0;

    std::cout << "[*] Mapping file in memory (mmap + OpenMP)...\n";
    auto start_io = std::chrono::high_resolution_clock::now();
    
    unsigned char* input = parallel_file_read(filename, &num_words);
    
    auto end_io = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> io_time = end_io - start_io;

    if (!input || num_words == 0) {
        std::cerr << "[-] Error: empty or non-existent file.\n";
        return 1;
    }

    std::cout << "[+] " << num_words << " words loaded in " << io_time.count() << " ms.\n";
    std::cout << "[*] Starting SHA-256 processing...\n";

    // Start timer GPU/CPU
    auto start_exec = std::chrono::high_resolution_clock::now();
    
    // Questa chiamata salta dentro il tuo kernel CUDA (o codice C)
    run_sha256_kernel(input, num_words);
    
    auto end_exec = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> exec_time = end_exec - start_exec;

    std::cout << "[+] Kernel execution completed in " << exec_time.count() << " ms.\n";

    free(input);
    return 0;
}