#include "../include/file_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>

// Definition of the alignment required by the CUDA kernel (64 bytes for SHA-256)
#define ALIGNED_WIDTH 64

unsigned char* parallel_file_read(const char* filename, int* num_words) {
    int fd = open(filename, O_RDONLY);
    if (fd == -1) {
        fprintf(stderr, "[-] Error: Impossible to open the file %s\n", filename);
        return NULL;
    }

    struct stat sb;
    if (fstat(fd, &sb) == -1) {
        fprintf(stderr, "[-] Error: fstat failed\n");
        close(fd);
        return NULL;
    }

    size_t file_size = sb.st_size;
    if (file_size == 0) {
        fprintf(stderr, "[-] Error: The file is empty\n");
        close(fd);
        *num_words = 0;
        return NULL;
    }

    // 1. File mapping in RAM for ultra-high performance access
    char* file_data = (char*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (file_data == MAP_FAILED) {
        fprintf(stderr, "[-] Error: mmap failed\n");
        close(fd);
        return NULL;
    }

        // 2. Prima passata (Parallela): Conteggio delle parole (newline)
    int word_count = 0;
    
    #pragma omp parallel for reduction(+:word_count)
    for (size_t i = 0; i < file_size; i++) {
        if (file_data[i] == '\n') {
            word_count++;
        }
    }
    
    // Handling of the last word if the file does not end with a newline
    if (file_size > 0 && file_data[file_size - 1] != '\n') {
        word_count++;
    }
    *num_words = word_count;

    // 3. Memory allocation for the host array already aligned (calloc initializes the memory)
    // We use calloc so that the padding with zeros 0x00 is already partially done!
    unsigned char* output = (unsigned char*)calloc(word_count * ALIGNED_WIDTH, sizeof(unsigned char));
    if (!output) {
        fprintf(stderr, "[-] Error: Memory allocation for the array failed\n");
        munmap(file_data, file_size);
        close(fd);
        return NULL;
    }

    // 4. Very light sequential pass: we find the starting indices of each row
    // This is a very light pass that creates an index of the starting positions of each word, which will be used in the parallel extraction phase.
    size_t* line_offsets = (size_t*)malloc((word_count + 1) * sizeof(size_t));
    line_offsets[0] = 0;
    
    int current_line = 1;
    for (size_t i = 0; i < file_size; i++) {
        if (file_data[i] == '\n') {
            line_offsets[current_line++] = i + 1;
        }
    }

    // 5. Parallel extraction (OpenMP) of the words and copy to the aligned array
    #pragma omp parallel for
    for (int i = 0; i < word_count; i++) {
        size_t start = line_offsets[i];
        size_t end = (i == word_count - 1) ? file_size : (line_offsets[i + 1] - 1);
        
        // Cleaning the Carriage Return '\r' if the file is in Windows format
        if (end > start && file_data[end - 1] == '\r') {
            end--;
        }

        size_t length = end - start;
        
        // Safety: Truncate the word if it exceeds the maximum length of 56 characters
        if (length > MAX_WORD_LENGTH) {
            length = MAX_WORD_LENGTH; 
        }

        // Copy the word to the beginning of its 64-byte block in the output array
        memcpy(&output[i * ALIGNED_WIDTH], &file_data[start], length);
        output[i * ALIGNED_WIDTH + length] = '\0'; // Add the string terminator
    }

    // 6. Cleaning and resource release
    free(line_offsets);
    munmap(file_data, file_size);
    close(fd);

    return output;
}