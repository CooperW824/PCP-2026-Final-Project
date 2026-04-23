#! /bin/bash 

module load xl_r spectrum-mpi

# Strong Scaling Experiments
for ((i = 2; i < 65; i *= 2)); do
	mpirun -np $i --bind-to core  ./build/mpi-lu-parallel-IO.bin ./14x14.mat ./14x14_upper.mat 14
done




