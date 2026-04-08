CXX = g++
NVCC = nvcc
# Aggiusta il valore sm_70 con l'architettura della tua GPU
NVCCFLAGS = -O3 -Xcompiler -fopenmp -arch=sm_70 -Xptxas -dlcm=ca
# Aggiornato a sse4.2 per la massima compatibilità SIMD
CFLAGS = -O3 -fopenmp -msse4.2 -march=native

SRC = src
INC = include
HIST = $(SRC)/optimization_history

# File Oggetto Condivisi (Compilati una sola volta)
COMMON_OBJS = main.o file_reader.o

# Target finali generati (Aggiunto sha256_simd)
TARGETS = sha256_best sha256_naive sha256_v1 sha256_v2 sha256_exp sha256_cpu sha256_simd

all: $(TARGETS)

# 1. Compilazione moduli condivisi
main.o: $(SRC)/main.cpp
	$(CXX) $(CFLAGS) -c $< -o $@

file_reader.o: $(SRC)/file_reader.cpp
	$(CXX) $(CFLAGS) -c $< -o $@

# 2. Generazione Eseguibili (Ogni kernel si fonde col main.o)
sha256_best: $(COMMON_OBJS) $(SRC)/sha256_kernel.cu
	$(NVCC) $(NVCCFLAGS) $(SRC)/sha256_kernel.cu $(COMMON_OBJS) -o $@

sha256_naive: $(COMMON_OBJS) $(HIST)/sha256_naive.cu
	$(NVCC) $(NVCCFLAGS) $(HIST)/sha256_naive.cu $(COMMON_OBJS) -o $@

sha256_v1: $(COMMON_OBJS) $(HIST)/sha256_v1_tecnica.cu
	$(NVCC) $(NVCCFLAGS) $(HIST)/sha256_v1_tecnica.cu $(COMMON_OBJS) -o $@

sha256_v2: $(COMMON_OBJS) $(HIST)/sha256_v2_tecnica.cu
	$(NVCC) $(NVCCFLAGS) $(HIST)/sha256_v2_tecnica.cu $(COMMON_OBJS) -o $@

sha256_exp: $(COMMON_OBJS) $(HIST)/sha256_experimental.cu
	$(NVCC) $(NVCCFLAGS) $(HIST)/sha256_experimental.cu $(COMMON_OBJS) -o $@

sha256_cpu: $(COMMON_OBJS) $(SRC)/sha256_scalar.c
	$(CXX) $(CFLAGS) $(SRC)/sha256_scalar.c $(COMMON_OBJS) -o $@

# Regola per la versione SIMD
sha256_simd: $(COMMON_OBJS) $(SRC)/sha256_simd.c
	$(CXX) $(CFLAGS) $(SRC)/sha256_simd.c $(COMMON_OBJS) -o $@

clean:
	rm -f *.o $(TARGETS)