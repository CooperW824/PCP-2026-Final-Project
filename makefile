CCFLAGS = -Wall -Wextra -O3
CUDAFLAGS = -Wall -Wextra -O3

all: build/matrix-generator.bin build/mpi-ge-serial-IO.bin build/mpi-ge-parallel-IO.bin build/serial-ge.bin

build/matrix-generator.bin: Utils/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin Utils/matrix-generator.c

build/mpi-ge-serial-IO.bin: MPI-Serial-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-ge-serial-IO.bin MPI-Serial-IO/main.c

build/mpi-ge-parallel-IO.bin: MPI-Parallel-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-ge-parallel-IO.bin MPI-Parallel-IO/main.c

build/cuda-only-ge.bin: CUDA/cuda_only_ge.cu
	nvcc $(CUDAFLAGS) -gencode arch=compute_70,code=sm_70 cuda_only_ge.cu -o build/cuda-only-ge.bin

build/serial-ge.bin: Serial/serial_ge.c
	gcc $(CCFLAGS) -o build/serial-ge.bin Serial/serial_ge.c

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

