CCFLAGS = -Wall -Wextra -O3

all: build/matrix-generator.bin build/mpi-gaussian-elimination.bin

build/matrix-generator.bin: src/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin src/matrix-generator.c

build/mpi-gaussian-elimination.bin: src/mpi-gaussian-elimination.c
	mpicc $(CCFLAGS) -o build/mpi-gaussian-elimination.bin src/mpi-gaussian-elimination.c

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

