#!/bin/bash -x

for size in 10 11 12 13 14 15; do
  echo "Running CUDA Version $size"
  ./cuda_v $size matrix_$size.mat out_$size.mat 1024
done