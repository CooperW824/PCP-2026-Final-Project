#! /bin/bash 

module load xl_r spectrum-mpi

# Weak Scaling Experiments

for i in {1..6}; do
	mat_size=$((i+9))
	procs=$((2**i))

	mpirun -np $procs --bind-to core  ./build/mpi-ge-parallel-IO.bin ./${mat_size}x${mat_size}.mat ./${mat_size}x${mat_size}_upper.mat $mat_size
done
