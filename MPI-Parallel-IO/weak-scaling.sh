#! /bin/bash 

module load xl_r spectrum-mpi

# Weak Scaling Experiments

for i in {1..4}; do
	mat_size=$((i+11))
	procs=$((4**i))

	mpirun -np $procs --bind-to core  ./build/mpi-ge-parallel-IO.bin ./${mat_size}x${mat_size}.mat ./${mat_size}x${mat_size}_upper.mat $mat_size
done
