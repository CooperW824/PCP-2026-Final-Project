#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<stdbool.h>
#include<math.h>
#include <unistd.h>
#include <fcntl.h>
#include<cuda.h>
#include<cuda_runtime.h>

typedef uint64_t ticks;

#define TICKS_PER_SECOND 250000000.0
#define DEBUG

static __inline__ ticks getticks(void) {
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}

void print_matrix(double* A, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      printf("%8.3f ", A[i*n + j]);
    }
    printf("\n");
  }
  printf("\n");
}

double* read_file(char* file, int n) {
  FILE* f = fopen(file, "rb");
  if (!f) {
    perror("Error opening file");
    return NULL;
  }

  size_t count = (size_t)n * (size_t)n;
  size_t bytes = count * sizeof(double);

  double* buffer;
  cudaMallocManaged(&buffer, bytes);
  if (!buffer) {
    perror("cudaMallocManaged failed");
    fclose(f);
    return NULL;
  }

  size_t items_read = fread(buffer, sizeof(double), count, f);

  if (items_read != count) {
    fprintf(stderr, "Error: expected %zu doubles, got %zu\n", count, items_read);
    cudaFree(buffer);
    fclose(f);
    return NULL;
  }

  fclose(f);
  return buffer;
}

__global__ void normalize(double * matrix, int offset, int n, double pivot) {
  unsigned int index  = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int stride = blockDim.x * gridDim.x;

  for (unsigned int i = index + offset; i < n; i += stride) {
  	matrix[offset*n + i] /= pivot;
  }
}


// TODO shared memory for factor should make it faster
__global__ void elimination(double* matrix, int n, int i) {
  int j = blockIdx.x + i + 1;
  if (j >= n) return;

  int offset = threadIdx.x;
  int stride = blockDim.x;

  double factor = matrix[j*n + i];
  for (int k = i + offset; k < n; k += stride) {
      matrix[j*n + k] -= factor * matrix[i*n + k];
  }
}

int main(int argc, char* argv[]) {
	if (argc != 4) {
    printf("Incorrect number of input parameters");
    return 0;
  }

	int n = 1 << atoi(argv[1]);
  char* filename = argv[2];
  double *matrix = read_file(filename, n);
  int threadsPerBlock = atoi(argv[3]);
  int numBlocks = n-1;

  cudaMemPrefetchAsync(matrix, n*n*sizeof(double), 0, 0);

  #ifdef DEBUG
  print_matrix(matrix, n);
  #endif
  ticks start = getticks();

  for (int i = 0; i < n; i++) {
  	// max pivot
	  int max_row = i;
	  double max_pivot = fabs(matrix[i*n + i]);
	  for (int j = i+1; j < n; j++) {
	    if (fabs(matrix[j*n + i]) > max_pivot) {
	      max_pivot = fabs(matrix[j*n + i]);
	      max_row = j;
	    }
	  }

    #ifdef DEBUG
    printf("Max row %d Max pivot %lf\n", max_row, max_pivot);
    #endif

	  // TODO is a memcpy or smth faster?
	  // swap elements in rows
		for (int j = 0; j < n; j++) {
    	double temp = matrix[i*n + j];
    	matrix[i*n + j] = matrix[max_row*n + j];
    	matrix[max_row*n + j] = temp;
		}

    #ifdef DEBUG
    printf("Swapped\n");
    print_matrix(matrix, n);
    #endif

    numBlocks = (i < n - 1) ? (n - i - 1) : 1;

    // normalize
    double pivot = matrix[i*n + i];
    normalize<<<numBlocks, threadsPerBlock>>>(matrix, i, n, pivot);
  	cudaDeviceSynchronize();

    #ifdef DEBUG
    printf("Normalized\n");
    print_matrix(matrix, n);
    #endif

  	// elimination step
  	elimination<<<numBlocks, threadsPerBlock>>>(matrix, n, i);
	  cudaDeviceSynchronize();
    
    #ifdef DEBUG
    printf("Eliminated\n");
    print_matrix(matrix, n);
    #endif
	}

  ticks finish = getticks();
  printf("Total time for CUDA Gaussian Elimination is %lf seconds\n", (double)(finish - start) / TICKS_PER_SECOND);
  print_matrix(matrix, n);

  cudaFree(matrix);
}