#! /bin/bash 

module load xl_r spectrum-mpi

# Strong Scaling Experiments
for ((i = 2; i < 65; i *= 2)); do
	mpirun -np $i --bind-to core  ./build/mpi-ge-parallel-IO.bin ./14x14.mat ./14x14_upper.mat 14
done

# Weak Scaling Experiments
for i in {1..6}; do
	mat_size=$((i+9))
	procs=$((2**i))

	mpirun -np $procs --bind-to core  ./build/mpi-ge-parallel-IO.bin ./${mat_size}x${mat_size}.mat ./${mat_size}x${mat_size}_upper.mat $mat_size
done


