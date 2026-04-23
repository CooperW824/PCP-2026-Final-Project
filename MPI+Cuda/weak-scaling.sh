#! /bin/bash 

module load xl_r spectrum-mpi cuda/11.2

# Weak Scaling Experiments
for i in {1..6}; do
	mat_size=$((i+9))
	procs=$((2**i))

	mpirun -np $procs --bind-to core ./build/mpi-cuda-lu.bin ./${mat_size}x${mat_size}.mat ./${mat_size}x${mat_size}_upper.mat $mat_size 1024
done
