CCFLAGS = -Wall -Wextra -O3
CUDAFLAGS = -O3

all: build/matrix-generator.bin build/mpi-ge-serial-IO.bin build/mpi-ge-parallel-IO.bin build/serial-ge.bin build/mpi-cuda.bin

build/matrix-generator.bin: Utils/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin Utils/matrix-generator.c

build/mpi-ge-serial-IO.bin: MPI-Serial-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-ge-serial-IO.bin MPI-Serial-IO/main.c

build/mpi-ge-parallel-IO.bin: MPI-Parallel-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-ge-parallel-IO.bin MPI-Parallel-IO/main.c

build/cuda-only-ge.bin: CUDA/cuda_only_ge.cu
	nvcc $(CUDAFLAGS) -gencode arch=compute_70,code=sm_70 CUDA/cuda_only_ge.cu -o build/cuda-only-ge.bin

build/serial-ge.bin: Serial/serial_ge.c
	gcc $(CCFLAGS) -o build/serial-ge.bin Serial/serial_ge.c

build/mpi-cuda.bin: MPI+Cuda/cuda.cu MPI+Cuda/main.c
	nvcc $(CUDAFLAGS) -gencode arch=compute_70,code=sm_70 MPI+Cuda/cuda.cu -c -o build/cuda-no-mpi.o
	mpixlc $(CCFLAGS) MPI+Cuda/main.c -c -o build/mpi-no-cuda.o
	mpixlc -O3 build/cuda-no-mpi.o build/mpi-no-cuda.o -o ./build/mpi-cuda.bin -L/usr/local/cuda-11.2/lib64/ -lcudadevrt -lcudart -lstdc++ 

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

