CCFLAGS = -Wall -Wextra -O3
CUDAFLAGS = -O3

all: build/matrix-generator.bin build/mpi-lu-serial-IO.bin build/mpi-lu-parallel-IO.bin build/serial-lu.bin build/mpi-cuda-lu.bin

build/matrix-generator.bin: Utils/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin Utils/matrix-generator.c

build/mpi-lu-serial-IO.bin: MPI-Serial-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-lu-serial-IO.bin MPI-Serial-IO/main.c

build/mpi-lu-parallel-IO.bin: MPI-Parallel-IO/main.c
	mpicc $(CCFLAGS) -o build/mpi-lu-parallel-IO.bin MPI-Parallel-IO/main.c

build/cuda-only-lu.bin: CUDA/cuda_only_lu.cu
	nvcc $(CUDAFLAGS) -gencode arch=compute_70,code=sm_70 CUDA/cuda_only_lu.cu -o build/cuda-only-lu.bin

build/serial-lu.bin: Serial/serial_lu.c
	gcc $(CCFLAGS) -o build/serial-lu.bin Serial/serial_lu.c

build/mpi-cuda-lu.bin: MPI+Cuda/cuda.cu MPI+Cuda/main.c
	nvcc $(CUDAFLAGS) -gencode arch=compute_70,code=sm_70 MPI+Cuda/cuda.cu -c -o build/cuda-no-mpi.o
	mpixlc $(CCFLAGS) MPI+Cuda/main.c -c -o build/mpi-no-cuda.o
	mpixlc -O3 build/cuda-no-mpi.o build/mpi-no-cuda.o -o ./build/mpi-cuda-lu.bin -L/usr/local/cuda-11.2/lib64/ -lcudadevrt -lcudart -lstdc++ 

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

