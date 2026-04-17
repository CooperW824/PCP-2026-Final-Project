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
#define EPSILON 1e-8
//#define DEBUG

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

void write_matrix(double *matrix, char *filename, int n) {
  int fd = open(filename, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd == -1) {
    perror("Error opening output matrix file");
    return;
  }

  size_t total = (size_t)n * (size_t)n * sizeof(double);

  ssize_t w = write(fd, matrix, total);
  if (w != (ssize_t)total) {
    perror("matrix output file write failed");
    close(fd);
    return;
  }

  // Write has a max of 2GB so we need to divide the matrix in to 8 chunks
  int total_bytes_written = 0;
  for (int i = 0; i < 8; i++) {
    int bytes_written = write(fd, matrix + (i * ((n*n) / 8)), (total) / 8);
    if (bytes_written == -1) {
      perror("Error writing to file\n");
      close(fd);
      free(matrix);
    }
    total_bytes_written += bytes_written;
  }
  printf("bytes written: %d\n", total_bytes_written);

  close(fd);
}

// find max with striding
__global__ void find_pivot(double* matrix, int n, int i, double* max_pivot, int* max_row) {
    extern __shared__ double pivot_values[];
    int* pivot_indexes = (int*)&pivot_values[blockDim.x];

    double local_max = 0.0;
    int local_idx = i;

    for (int j = i + threadIdx.x; j < n; j += blockDim.x) {
        double val = fabs(matrix[j*n + i]);
        if (val > local_max) {
            local_max = val;
            local_idx = j;
        }
    }

    pivot_values[threadIdx.x] = local_max;
    pivot_indexes[threadIdx.x] = local_idx;
    __syncthreads();

    // binary search
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            if (pivot_values[threadIdx.x + stride] > pivot_values[threadIdx.x]) {
                pivot_values[threadIdx.x] = pivot_values[threadIdx.x + stride];
                pivot_indexes[threadIdx.x] = pivot_indexes[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *max_pivot = pivot_values[0];
        *max_row = pivot_indexes[0];
    }
}


__global__ void elimination(double* matrix, int n, int i) {
    int j = blockIdx.x + i + 1;
    if (j >= n) return;

    int offset = threadIdx.x;
    int stride = blockDim.x;

    double pivot = matrix[i*n + i];
    double factor = matrix[j*n + i];

    for (int k = i + offset; k < n; k += stride) {
        matrix[j*n + k] -= factor * (matrix[i*n + k] / pivot);
        if (fabs(matrix[j*n + k]) < EPSILON) {
          matrix[j*n + k] = 0;
        }
    }
}

int main(int argc, char* argv[]) {
        if (argc != 5) {
    printf("Incorrect number of input parameters");
    return 0;
  }

  char *input_filename = argv[2];
  char *output_filename = argv[3];

  int n = 1 << atoi(argv[1]);
  int threadsPerBlock = atoi(argv[4]);
  int numBlocks = n-1;

  ticks start_read = getticks();
  double *matrix = read_file(input_filename, n);
  ticks finish_read = getticks();

  printf("Running Gaussian Elimination with only CUDA for %d x %d matrix\n", n, n);
  printf("Total time for CUDA read is %lf seconds\n", (double)(finish_read - start_read) / TICKS_PER_SECOND);

  cudaMemPrefetchAsync(matrix, n*n*sizeof(double), 0, 0);

  #ifdef DEBUG
  print_matrix(matrix, n);
  #endif

  ticks total_max = 0;
  ticks total_elim = 0;
  ticks total_swap = 0;
  ticks start_swap = 0;
  ticks start = getticks();

  double *max_pivot;
  int *max_row;
  cudaMallocManaged(&max_pivot, sizeof(double));
  cudaMallocManaged(&max_row, sizeof(int));

  for (int i = 0; i < n; i++) {

    ticks start_max = getticks();
    int threads = 256;
    size_t shared_mem = threads * sizeof(double) + threads * sizeof(int);

    find_pivot<<<1, threads, shared_mem>>>(matrix, n, i, max_pivot, max_row);
    cudaDeviceSynchronize();
    //printf("max pivot %lf at %d", *max_pivot, *max_row);

    #ifdef DEBUG
    printf("Max row %d Max pivot %lf\n", *max_row, *max_pivot);
    #endif

    start_swap = getticks();

    // TODO would a kernel be faster
    // swap elements in rows
    for (int j = 0; j < n; j++) {
      double temp = matrix[i*n + j];
      matrix[i*n + j] = matrix[(*max_row)*n + j];
      matrix[(*max_row)*n + j] = temp;
    }

    #ifdef DEBUG
    printf("Swapped\n");
    print_matrix(matrix, n);
    #endif

    numBlocks = (i < n - 1) ? (n - i - 1) : 1;

    ticks end_max = getticks();
    total_max += (end_max - start_max);
    total_swap += (end_max - start_swap);

    elimination<<<numBlocks, threadsPerBlock>>>(matrix, n, i);
    cudaDeviceSynchronize();

    ticks end_elim = getticks();
    total_elim += (end_elim - end_max);

    #ifdef DEBUG
    printf("Eliminated\n");
    print_matrix(matrix, n);
    #endif
  }

  ticks finish = getticks();
  printf("Total time for CUDA computation is %lf seconds\n", (double)(finish - start) / TICKS_PER_SECOND);

  printf("with find max+swap at %lfswap at %lf elimination at %lf seconds\n", (double)(total_max) / TICKS_PER_SECOND, (double)(total_swap) / TICKS_PER_SECOND, (double)(total_elim) / TICKS_PER_SECOND);

  #ifdef DEBUG
  print_matrix(matrix, n);
  #endif

  ticks start_write = getticks();
  write_matrix(matrix, output_filename, n);
  ticks finish_write = getticks();
  printf("Total time for CUDA write is %lf seconds\n", (double)(finish_write - start_write) / TICKS_PER_SECOND);

  cudaFree(matrix);
}