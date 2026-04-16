#! /bin/bash 

for i in {10..15}; do
	./build/matrix-generator.bin ./${i}x${i}.mat $i
done
