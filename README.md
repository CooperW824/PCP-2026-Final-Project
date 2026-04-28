# Parallel Programming and Computing Spring 2026 Final Project

For our final project we analyze the performance of LU decomposition when parallelized using MPI and CUDA. We created a number of implementations to perform LU decomposition using different parallelization strategies and compare their relative performance. We found that our MPI and CUDA hybrid algorithm was slower than MPI or CUDA when utilized individually. We believe there are still significant improvements that we can make to enable our MPI and CUDA

## Compiling and Running the Program

We provide a makefile for compiling each of the different implementations and some helper utilities:

First load the required modules: 

		module load xl_r spectrum-mpi cuda/11.2

Then with the current working directory set to the root of the project, run:

		make build && make all

This will compile all of the implementations and our `matrix-generator` helper tool.

Once everything is compiled, in order to run the program you need a binary matrix file to provide as input. We can use the matrix generator utility to create this. For two or four GPU ranks we recommend matrices that are $2^{10} \times 2^{10}$ or $2^{11} \times 2^{11}$. To make these matrices run the following commands:

		./build/matrix-generator.bin ./10x10.mat 10
		./build/matrix-generator.bin ./11x11.mat 11

The matrix generator takes two arguments, the path to store the output in, and the $log_2(\text{matrix size})$.

Lastly, to run the MPI and CUDA implementation across two or four GPUs you can utilize MPI: 

		mpirun -np 2 --bind-to core ./build/mpi-cuda-lu.bin ./10x10.mat ./10x10_output.mat 10 1024
		mpirun -np 4 --bind-to core ./build/mpi-cuda-lu.bin ./11x11.mat ./11x11_output.mat 11 1024

The MPI-CUDA implementation accepts 4 arguments, the input matrix file, the path to the output matrix file, the $log_2(\text{matrix size})$, and the number of threads per block to utilize.


To preserve space, matrices are stored in a binary file format. This means that they are not human readable by default. To preview the matrix in a human readable format we provide a helper utility:

		python3 ./Utils/matrix_previewer.py ./matrix_to_preview.mat <size_of_matrix> > ./matrix_human_readable.txt

The size of the matrix needs to be the number of rows in the matrix **NOT** the $log_2(\text{matrix size})$.


