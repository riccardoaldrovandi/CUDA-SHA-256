#ifndef FILE_READER_H
#define FILE_READER_H

// Constants for word length and maximum number of words
#define MAX_WORD_LENGTH 56
#define MAX_WORDS 10000000 

#ifdef __cplusplus
extern "C" {
#endif

// Prototype for the mmap + OpenMP function
unsigned char* parallel_file_read(const char* filename, int* num_words);

#ifdef __cplusplus
}
#endif

#endif // FILE_READER_H