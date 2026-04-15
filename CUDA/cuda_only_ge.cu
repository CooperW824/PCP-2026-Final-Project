#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<stdbool.h>
#include<math.h>
#include<cuda.h>
#include<cuda_runtime.h>

typedef uint64_t ticks;

#define TICKS_PER_SECOND 250000000.0

static __inline__ ticks getticks(void) {
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}

// HELPER FUNCTION
void print_matrix(float* A, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n + 1; j++) {
      printf("%8.3f ", A[i*(n+1) + j]);
    }
    printf("\n");
  }
  printf("\n");
}

// TODO fix, this is for testing
float* read_file(char* file, int n) {
  FILE *fptr;
  fptr = fopen(file, "r");
  if (fptr == NULL) {
    printf("Error opening file");
    return NULL;
  }

  float* matrix;
  cudaMallocManaged(&matrix, n*(n+1)*sizeof(float));
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n+1; j++) {
      fscanf(fptr, "%f", &matrix[i*(n+1) + j]);
    }
  }

  fclose(fptr);
  return matrix;
}


__global__ void normalize(float * matrix, int offset, int n, float pivot) {
  unsigned int index  = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int stride = blockDim.x * gridDim.x;

  for (unsigned int i = index + offset; i < n+1; i += stride) {
  	matrix[offset*(n+1) + i] /= pivot;
  }
}


// TODO shared memory for factor should make it faster
__global__ void elimination(float* matrix, int n, int i) {
  int j = blockIdx.x + i + 1;
  if (j >= n) return;

  int offset = threadIdx.x;
  int stride = blockDim.x;

  float factor = matrix[j*(n+1) + i];
  for (int k = i + offset; k < (n+1); k += stride) {
      matrix[j*(n+1) + k] -= factor * matrix[i*(n+1) + k];
  }
}

int main(int argc, char* argv[]) {
	if (argc != 4) {
    printf("Incorrect number of input parameters");
    return 0;
  }

	int n = atoi(argv[1]); //TODO 1 << argv[1]
  char* filename = argv[2];
  float *matrix = read_file(filename, n);
  int threadsPerBlock = atoi(argv[3]);

  cudaMemPrefetchAsync(matrix, n*(n+1)*sizeof(float), 0, 0);

  print_matrix(matrix, n);
  ticks start = getticks();

  for (int i = 0; i < n; i++) {
  	// max pivot
	  int max_row = i;
	  float max_pivot = fabs(matrix[i*(n+1) + i]);
	  for (int j = i+1; j < n; j++) {
	    if (fabs(matrix[j*(n+1) + i]) > max_pivot) {
	      max_pivot = fabs(matrix[j*(n+1) + i]);
	      max_row = j;
	    }
	  }

    printf("Max row %d Max pivot %f\n", max_row, max_pivot);

	  // TODO is a memcpy or smth faster?
	  // swap elements in rows
		for (int j = 0; j < n+1; j++) {
    	float temp = matrix[i*(n+1) + j];
    	matrix[i*(n+1) + j] = matrix[max_row*(n+1) + j];
    	matrix[max_row*(n+1) + j] = temp;
		}

    printf("Swapped\n");
    print_matrix(matrix, n);

    // normalize
    float pivot = matrix[i*(n+1) + i];
    normalize<<<numBlocks, threadsPerBlock>>>(matrix, i, n, pivot);
  	cudaDeviceSynchronize();

    printf("Normalized\n");
    print_matrix(matrix, n);

  	// elimination step
    numBlocks = n - i - 1;
  	elimination<<<numBlocks, threadsPerBlock>>>(matrix, n, i);
	  cudaDeviceSynchronize();

    printf("Eliminated\n");
    print_matrix(matrix, n);
	}

  ticks finish = getticks();
  printf("Total time for CUDA Gaussian Elimination is %lf seconds\n", (double)(finish - start) / TICKS_PER_SECOND);
  print_matrix(matrix, n);

  cudaFree(matrix);
}