#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#define EPSILON 1e-8

extern "C" {

bool submatrix_alloc(double **submatrix, size_t matrix_cols,
                     size_t submatrix_rows);
bool pivot_data_alloc(double **pivot, int **row);
bool pivot_row_alloc(double **pivot_row, size_t matrix_size);
void pivot_data_free(double *pivot, int *row);
void submatrix_free(double *submatrix);
void pivot_row_free(double *pivot_row);
void move_to_CPU(double *ptr, size_t size);
void move_to_GPU(double *ptr, size_t size, uint8_t device);

/**
 * @brief Finds the max pivot value and the row that contains that pivot value
 * for the local submatrix.
 *
 * @param submatrix The rank-local submatrix.
 * @param matrix_size The number of columns in the submatrix
 * @param submatrix_rows The number of rows that the submatrix is responsible
 * for
 * @param iteration_num The current iteration for the GE process.
 * @param max_pivot The max pivot for the submatrix
 * @param max_row The max row for the submatrix
 * @param cuda_device the cuda device to run the kernel on
 * @param threads_per_block the number of threads per block to run with
 * @param current_rank the number of the rank that is running the kernel
 */
void find_submatrix_max_pivot(double *submatrix, size_t matrix_size,
                              size_t submatrix_rows, size_t iteration_num,
                              double *max_pivot, int *max_row,
                              uint8_t cuda_device, size_t threads_per_block,
                              size_t current_rank);

/**
 * @brief Performs elimination on a submatrix. If the submatrix contains only
 * data from before the current iteration then the submatrix is unmodified. If
 * the submatrix contains data that has some data from before the current
 * iteration then only the data after the current iteration will be modified.
 *
 * @param submatrix the submatrix to process.
 * @param pivot_row the full row of data to be used in the elimination.
 * @param num_cols the number of columns in the matrix
 * @param submatrix_rows the number of rows that the submatrix contains
 * @param elim_iteration the current iteration for the elimination
 * @param cuda_device the cuda device to run the elimination on
 * @param threads_per_block the number of threads per block to run with
 * @param current_rank the rank of the current process.
 */
void eliminate_submatrix(double *submatrix, double *pivot_row, size_t num_cols,
                         size_t submatrix_rows, size_t elim_iteration,
                         uint8_t cuda_device, size_t threads_per_block,
                         int current_rank);
}

bool submatrix_alloc(double **submatrix, size_t matrix_cols,
                     size_t submatrix_rows) {
  cudaMallocManaged(submatrix, matrix_cols * submatrix_rows * sizeof(double));
  if ((*submatrix) == NULL) {
    return false;
  }

  return true;
}

bool pivot_data_alloc(double **pivot, int **row) {
  cudaMallocManaged(pivot, sizeof(double));
  if ((*pivot) == NULL) {
    return false;
  }

  cudaMallocManaged(row, sizeof(int));
  if ((*row) == NULL) {
    cudaFree(pivot);
    return false;
  }

  return true;
}

bool pivot_row_alloc(double **pivot_row, size_t matrix_size) {
  cudaMallocManaged(pivot_row, matrix_size * sizeof(double));
  if (*pivot_row == NULL) {
    return false;
  }

  return true;
}

void pivot_data_free(double *pivot, int *row) {
  cudaFree(pivot);
  cudaFree(row);
}
void submatrix_free(double *submatrix) { cudaFree(submatrix); }
void pivot_row_free(double *pivot_row) { cudaFree(pivot_row); }

void move_to_CPU(double *ptr, size_t size) {
  cudaMemPrefetchAsync(ptr, size, cudaCpuDeviceId, 0);
  cudaDeviceSynchronize();
}

void move_to_GPU(double *ptr, size_t size, uint8_t device) {
  cudaMemPrefetchAsync(ptr, size, device, 0);
  cudaDeviceSynchronize();
}

// find max with striding
__global__ void find_pivot(double *submatrix, int num_cols, int submatrix_rows,
                           int iteration_num, double *max_pivot, int *max_row,
                           int current_rank) {
  extern __shared__ double pivot_values[];
  int *pivot_indexes = (int *)&pivot_values[blockDim.x];

  double local_max = 0.0;
  int local_idx = iteration_num;

  int rank_starting_row = submatrix_rows * current_rank;

  int local_iter_start = (iteration_num >= rank_starting_row)
                             ? (iteration_num - rank_starting_row)
                             : 0;

  for (int j = local_iter_start + threadIdx.x; j < submatrix_rows;
       j += blockDim.x) {
    double val = fabs(submatrix[j * num_cols + iteration_num]);
    if (val > local_max) {
      local_max = val;
      local_idx = j;
    }
  }

  pivot_values[threadIdx.x] = local_max;
  pivot_indexes[threadIdx.x] = local_idx;
  __syncthreads();

  // binary search
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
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

void find_submatrix_max_pivot(double *submatrix, size_t matrix_size,
                              size_t submatrix_rows, size_t iteration_num,
                              double *max_pivot, int *max_row,
                              uint8_t cuda_device, size_t threads_per_block,
                              size_t current_rank) {

  cudaSetDevice(cuda_device);

  if (current_rank < iteration_num / submatrix_rows) {
    *max_pivot = 0;
    *max_row = -1;
    return;
  }

  size_t shared_mem =
      threads_per_block * sizeof(double) + threads_per_block * sizeof(int);

  cudaMemPrefetchAsync(submatrix, matrix_size * submatrix_rows * sizeof(double),
                       cuda_device, 0);
  cudaMemPrefetchAsync(max_pivot, sizeof(double), cuda_device, 0);
  cudaMemPrefetchAsync(max_row, sizeof(int), cuda_device, 0);

  find_pivot<<<1, threads_per_block, shared_mem>>>(
      submatrix, matrix_size, submatrix_rows, iteration_num, max_pivot, max_row,
      current_rank);

  cudaDeviceSynchronize();

  // Force migration of results back to CPU before reading
  cudaMemPrefetchAsync(max_pivot, sizeof(double), cudaCpuDeviceId, 0);
  cudaMemPrefetchAsync(max_row, sizeof(int), cudaCpuDeviceId, 0);
  cudaDeviceSynchronize();

  *max_row += current_rank * submatrix_rows;
}

/**
 * @brief Performs elimination on the full submatrix. This kernel requires that
 * all rows in the submatrix are being eliminated. Should use the same number of
 * blocks per grid as the number of submatrix rows. Each row gets its own block.
 *
 * @param submatrix the submatrix to perform elimination on
 * @param pivot_row the full pivot row
 * @param num_cols the number of columns in the matrix
 * @param submatrix_rows the number of rows in the submatrix
 * @param elim_iteration the current iteration for Gaussian elimination
 */
__global__ void full_submatrix_elimination(double *submatrix, double *pivot_row,
                                           int num_cols, int submatrix_rows,
                                           int elim_iteration) {
  int submatrix_row_to_eliminate = blockIdx.x;
  if (submatrix_row_to_eliminate >= submatrix_rows)
    return;

  int offset = threadIdx.x;
  int stride = blockDim.x;

  double pivot = pivot_row[elim_iteration];
  double factor =
      submatrix[submatrix_row_to_eliminate * num_cols + elim_iteration];

  for (int k = elim_iteration + offset; k < num_cols; k += stride) {
    submatrix[submatrix_row_to_eliminate * num_cols + k] -=
        factor * (pivot_row[k] / pivot);

    if (fabs(submatrix[submatrix_row_to_eliminate * num_cols + k]) < EPSILON) {
      submatrix[submatrix_row_to_eliminate * num_cols + k] = 0;
    }
  }
}

/**
 * @brief Performs elimination on a portion of the submatrix. Only modifies the
 * rows that are > than the elimination iteration. Should use the same number of
 * blocks as the number of submatrix rows as each block is responsible for its
 * own row.
 *
 * @param submatrix The submatrix to perform the operation on
 * @param pivot_row The pivot row used in performing the elimination
 * @param num_cols The number of columns in the matrix
 * @param submatrix_rows the number rows in the submatrix
 * @param elim_iteration the current iteration of the overall gaussian
 * elimination.
 */
__global__ void partial_submatrix_elimination(double *submatrix,
                                              double *pivot_row, int num_cols,
                                              int submatrix_rows,
                                              int elim_iteration) {
  int submatrix_row_to_eliminate = blockIdx.x;

  if (submatrix_row_to_eliminate <= (elim_iteration % submatrix_rows) ||
      submatrix_row_to_eliminate > submatrix_rows)
    return;

  int offset = threadIdx.x;
  int stride = blockDim.x;

  double pivot = pivot_row[elim_iteration];
  double factor =
      submatrix[submatrix_row_to_eliminate * num_cols + elim_iteration];

  for (int k = elim_iteration + offset; k < num_cols; k += stride) {
    submatrix[submatrix_row_to_eliminate * num_cols + k] -=
        factor * (pivot_row[k] / pivot);
    if (fabs(submatrix[submatrix_row_to_eliminate * num_cols + k]) < EPSILON) {
      submatrix[submatrix_row_to_eliminate * num_cols + k] = 0;
    }
  }
}

void eliminate_submatrix(double *submatrix, double *pivot_row, size_t num_cols,
                         size_t submatrix_rows, size_t elim_iteration,
                         uint8_t cuda_device, size_t threads_per_block,
                         int current_rank) {
  cudaSetDevice(cuda_device);
  cudaMemPrefetchAsync(submatrix, num_cols * submatrix_rows * sizeof(double),
                       cuda_device, 0);
  cudaMemPrefetchAsync(pivot_row, num_cols * sizeof(double), cuda_device, 0);

  cudaDeviceSynchronize();

  int rank_owning_pivot = elim_iteration / submatrix_rows;

  // If the current rank is less than the rank owning the pivot, then there is
  // nothing to do Since the rank has already gone through the full elimination
  if (current_rank < rank_owning_pivot) {
    return;
  }

  if (current_rank == rank_owning_pivot) {
    // Here we do a partial submatrix elimination
    partial_submatrix_elimination<<<submatrix_rows, threads_per_block>>>(
        submatrix, pivot_row, num_cols, submatrix_rows, elim_iteration);
  } else {
    // All rows in the submatrix need to be eliminated so:
    full_submatrix_elimination<<<submatrix_rows, threads_per_block>>>(
        submatrix, pivot_row, num_cols, submatrix_rows, elim_iteration);
  }

  cudaDeviceSynchronize();
}
