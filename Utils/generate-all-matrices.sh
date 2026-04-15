#! /bin/bash 

for i in {8..15}; do
	./build/matrix-generator ./${i}x${i}.mat $i
done
