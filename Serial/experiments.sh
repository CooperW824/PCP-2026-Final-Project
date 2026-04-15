#! /bin/bash 

module load xl_r spectrum-mpi

# Strong Scaling Experiments
for ((i = 2; i < 65; i *= 2)); do
	./build/serial-ge.bin 14 ./14x14.mat ./14x14_upper.mat 
done

# Weak Scaling Experiments
for i in {1..6}; do
	mat_size=$((i+9))
	procs=$((2**i))

	./build/serial-ge.bin 14 ./${mat_size}x${mat_size}.mat ./${mat_size}x${mat_size}_upper.mat 
done


