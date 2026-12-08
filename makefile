CCFLAGS = -Wall -Wextra -O3
CUDAFLAGS = -O3

all: build/matrix-generator.bin build/mpi-lu-decomposition.bin

build/matrix-generator.bin: Utils/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin Utils/matrix-generator.c

build/mpi-lu-decomposition.bin: MPI-Serial-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-lu-decomposition.bin MPI-Serial-IO/main.c

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

