/**
 * @file MPI+Cuda/main.c
 * @author Cooper Werner & Xenia Khusid (wernec6, khusix)@rpi.edu
 * @brief Performs Gaussian elimination on a square matrix read from a file,
 * using MPI & CUDA for parallelization. The matrix is distributed across nodes
 * using many GPUs for processing and then the output is written to a file.
 * @version 0.1
 * @date 2026-04-14
 *
 * @copyright Copyright (c) Cooper Werner & Xenia Khusid, 2026
 */

#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

typedef uint64_t ticks;

// #define POWER9
#define EPSILON 1e-8
#define DEVICES_PER_NODE 6

#ifdef DEBUG
#define DEBUG(statement) statement
#else
#define DEBUG(statement)
#endif

#ifdef POWER9
// POWER9 specific timing function and macros for performance measurement
#define TICKS_PER_SECOND 250000000.0

// POWER9 specific function to read the time base register for timing purposes
static __inline__ ticks getticks(void) {
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__("mftb %0" : "=r"(tbl));
    __asm__ __volatile__("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}
#else
// Clock Monotonic timing function and macros for performance measurement
#define TICKS_PER_SECOND 1e9
static __inline__ ticks getticks(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (ticks)ts.tv_sec * TICKS_PER_SECOND + ts.tv_nsec;
}
#endif

/**
 * @brief Swaps the contents of two memory blocks.
 *
 * @param a Pointer to the first memory block.
 * @param b Pointer to the second memory block.
 * @param n The number of bytes to swap.
 */
void memswap(void *a, void *b, size_t n);

/**
 * @brief Uses MPI to pivot rows in a distributed matrix for Gaussian
 * elimination. Each process is responsible for a subset of the rows, and this
 * function ensures that the pivoting is done correctly across all processes.
 *
 * @param submatrix The local portion of the matrix that this process is
 * responsible for.
 * @param matrix_size The total size of the matrix (number of rows/columns).
 * @param rank The rank of the current process in the MPI communicator.
 * @param world_comm_size The total number of processes in the MPI communicator.
 * @param current_iter_num The current iteration number of the Gaussian
 * elimination process.
 * @param rank_starting_row The starting row index that this process is
 * responsible for.
 * @param number_of_rows_responsible_for The number of rows that this process is
 * responsible for.
 */
void pivot_rows(double *submatrix, int matrix_size, int rank,
                int world_comm_size, int current_iter_num,
                int rank_starting_row, int submatrix_rows);

/**
 * @brief Performs Gaussian elimination on a distributed matrix. Each process is
 * responsible for a subset of the rows, and this function ensures that the
 * elimination is done correctly across all processes, including communication
 * of pivot rows and updates to the submatrices.
 *
 * @param submatrix The local portion of the matrix that this process is
 * responsible for.
 * @param matrix_size The total size of the matrix (number of rows/columns).
 * @param rank The rank of the current process in the MPI communicator.
 * @param world_comm_size The total number of processes in the MPI communicator.
 * @param rank_starting_row The starting row index that this process is
 * responsible for.
 * @param number_of_rows_responsible_for The number of rows that this process is
 * responsible for.
 */
void gaussian_elimination(double *submatrix, int matrix_size, int rank,
                          int world_comm_size, int rank_starting_row,
                          int submatrix_rows, uint8_t cuda_device,
                          size_t threads_per_block);

/// ------------------ External CUDA Functions --------------------
extern bool submatrix_alloc(double **submatrix, size_t matrix_cols,
                            size_t submatrix_rows);
extern bool pivot_data_alloc(double **pivot, int **row);
extern bool pivot_row_alloc(double **pivot_row, size_t matrix_size);
extern void pivot_data_free(double *pivot, int *row);
extern void submatrix_free(double *submatrix);
extern void pivot_row_free(double *pivot_row);
extern void move_to_CPU(double *ptr, size_t size);
extern void move_to_GPU(double *ptr, size_t size, uint8_t device);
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
extern void find_submatrix_max_pivot(double *submatrix, size_t matrix_size,
                                     size_t submatrix_rows,
                                     size_t iteration_num, double *max_pivot,
                                     int *max_row, uint8_t cuda_device,
                                     size_t threads_per_block,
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
extern void eliminate_submatrix(double *submatrix, double *pivot_row,
                                size_t num_cols, size_t submatrix_rows,
                                size_t elim_iteration, uint8_t cuda_device,
                                size_t threads_per_block, int current_rank);

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr,
            "Usage: %s <input_file> <output_file> <matrix_size> "
            "<threads_per_block>\n",
            argv[0]);
    return EXIT_FAILURE;
  }

  DEBUG({ printf("Running In DEBUG MODE \n"); })

  char *input_file = argv[1];
  char *output_file = argv[2];
  int matrix_size = 1 << atoi(argv[3]);
  int threads_per_block = atoi(argv[4]);
  MPI_Init(&argc, &argv);
  int rank, world_comm_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_comm_size);

  int cuda_device = rank % DEVICES_PER_NODE;

  MPI_Barrier(MPI_COMM_WORLD);

  if (matrix_size % world_comm_size != 0) {
    if (rank == 0) {
      fprintf(stderr,
              "Matrix size must be divisible by the number of processes.\n");
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  ticks matrix_read_start, matrix_read_end, gaussian_elimination_start,
      gaussian_elimination_end, matrix_write_start, matrix_write_end;

  matrix_read_start = getticks();

  int submatrix_rows = matrix_size / world_comm_size;
  int rank_starting_row = rank * submatrix_rows;

  DEBUG({
    printf("Ranks: %d, Current Rank: %d, Matrix Size: %d, threads_per_block: "
           "%d, submatrix rows: "
           "%d, cuda_device %d \n",
           world_comm_size, rank, matrix_size, threads_per_block,
           submatrix_rows, cuda_device);
  })

  double *submatrix;

  if (!submatrix_alloc(&submatrix, matrix_size, submatrix_rows)) {
    if (rank == 0) {
      fprintf(stderr, "Failed to allocate memory for submatrix. ");
      MPI_Finalize();
      return EXIT_FAILURE;
    }
  }

  // Each Rank reads its own submatrix using MPI_File_read_at
  MPI_File input_matrix_file = MPI_FILE_NULL;
  MPI_File_open(MPI_COMM_WORLD, input_file, MPI_MODE_RDONLY, MPI_INFO_NULL,
                &input_matrix_file);

  MPI_File_read_at(
      input_matrix_file, rank * submatrix_rows * matrix_size * sizeof(double),
      submatrix, submatrix_rows * matrix_size, MPI_DOUBLE, MPI_STATUS_IGNORE);

  MPI_File_close(&input_matrix_file);

  matrix_read_end = getticks();

  if (rank == 0) {
    printf("Read %d x %d Matrix in parallel using %d processes: %lf(s) \n",
           matrix_size, matrix_size, world_comm_size,
           ((double)(matrix_read_end - matrix_read_start) / TICKS_PER_SECOND));
  }

  gaussian_elimination_start = getticks();

  gaussian_elimination(submatrix, matrix_size, rank, world_comm_size,
                       rank_starting_row, submatrix_rows, cuda_device,
                       threads_per_block);

  gaussian_elimination_end = getticks();

  if (rank == 0) {
    printf("Gaussian Elimination across %d processes: %lf(s) \n",
           world_comm_size,
           ((double)(gaussian_elimination_end - gaussian_elimination_start) /
            TICKS_PER_SECOND));
  }

  matrix_write_start = getticks();

  MPI_File output_matrix_file = MPI_FILE_NULL;

  MPI_File_open(MPI_COMM_WORLD, output_file, MPI_MODE_CREATE | MPI_MODE_WRONLY,
                MPI_INFO_NULL, &output_matrix_file);

  MPI_File_write_at(
      output_matrix_file, rank * submatrix_rows * matrix_size * sizeof(double),
      submatrix, submatrix_rows * matrix_size, MPI_DOUBLE, MPI_STATUS_IGNORE);

  MPI_File_close(&output_matrix_file);

  matrix_write_end = getticks();

  if (rank == 0) {
    printf(
        "Parallel Write %d x %d Matrix across %d processes: %lf(s) \n",
        matrix_size, matrix_size, world_comm_size,
        ((double)(matrix_write_end - matrix_write_start) / TICKS_PER_SECOND));
  }

  // This cleanup is technically only necessary on rank 0 since it's the only
  // one that allocated memory for full_matrix, but it's safe to free a null
  // pointer, so we can just free it on all ranks without needing an if
  // statement
  submatrix_free(submatrix);
  MPI_Finalize();
  return EXIT_SUCCESS;
}

void memswap(void *a, void *b, size_t n) {
  for (size_t i = 0; i < n; i++) {
    char temp = ((char *)a)[i];
    ((char *)a)[i] = ((char *)b)[i];
    ((char *)b)[i] = temp;
  }
}

void pivot_rows(double *submatrix, int matrix_size, int rank,
                int world_comm_size, int current_iter_num,
                int rank_starting_row, int submatrix_rows) {
  int rank_owning_pivot_row = current_iter_num / submatrix_rows;
  int local_pivot_row_index = current_iter_num % submatrix_rows;

  // 1. Each rank should find its pivot candidate for the current iteration
  // (the largest absolute value in the current column among the rows it is
  // responsible for)
  double *local_pivot_candidates = malloc(sizeof(double) * submatrix_rows);

  if (local_pivot_candidates == NULL) {
    fprintf(stderr, "Memory allocation failed\n");
    MPI_Finalize();
    exit(EXIT_FAILURE);
  }

  double *global_pivot_candidates = NULL;
  if (rank == rank_owning_pivot_row) {
    global_pivot_candidates = malloc(sizeof(double) * matrix_size);
    if (global_pivot_candidates == NULL) {
      fprintf(stderr, "Memory allocation failed\n");
      free(local_pivot_candidates);
      MPI_Finalize();
      exit(EXIT_FAILURE);
    }
  }

  for (int i = rank_starting_row; i < rank_starting_row + submatrix_rows; i++) {
    if (i >= current_iter_num) {
      local_pivot_candidates[i - rank_starting_row] = fabs(
          submatrix[(i - rank_starting_row) * matrix_size + current_iter_num]);
    } else {
      local_pivot_candidates[i - rank_starting_row] = 0.0;
    }
  }

  // 2. Use MPI to gather the pivot candidates from all ranks and determine the
  // global pivot row

  MPI_Gather(local_pivot_candidates, submatrix_rows, MPI_DOUBLE,
             global_pivot_candidates, submatrix_rows, MPI_DOUBLE,
             rank_owning_pivot_row, MPI_COMM_WORLD);

  int best_pivot_row = -1;
  int rows_to_swap[2] = {-1, -1};
  if (rank == rank_owning_pivot_row) {
    double max_pivot_value = -1.0;
    // Argmax over the global pivot candidates to find the best pivot row
    for (int i = 0; i < matrix_size; i++) {
      if (global_pivot_candidates[i] > max_pivot_value) {
        max_pivot_value = global_pivot_candidates[i];
        best_pivot_row = i;
      }
    }

    int best_pivot_owner_rank = best_pivot_row / submatrix_rows;

    if (best_pivot_row >= rank_starting_row &&
        best_pivot_row < rank_starting_row + submatrix_rows) {
      // The best pivot row is in the same rank, so we can just swap locally
      int local_best_pivot_index = best_pivot_row - rank_starting_row;
      if (local_best_pivot_index != local_pivot_row_index) {
        // Swap the local pivot row with the best pivot row in memory
        memswap(&submatrix[local_best_pivot_index * matrix_size],
                &submatrix[local_pivot_row_index * matrix_size],
                matrix_size * sizeof(double));
      }
    } else if (best_pivot_owner_rank != rank_owning_pivot_row) {
      // The best pivot row is in a different rank, so we need to swap
      // across ranks. We will send our current pivot row to the best pivot's
      // owner and receive the best pivot row from them.
      rows_to_swap[0] = local_pivot_row_index;
      rows_to_swap[1] = best_pivot_row;
    }
  }

  // 3. Broadcast the rows to swap information to all ranks so they can perform
  // the necessary swaps
  MPI_Bcast(rows_to_swap, 2, MPI_INT, rank_owning_pivot_row, MPI_COMM_WORLD);

  if (rows_to_swap[0] == -1 && rows_to_swap[1] == -1) {
    // No cross-rank swap needed, so we can just return
    free(local_pivot_candidates);
    free(global_pivot_candidates);
    return;
  }

  best_pivot_row = rows_to_swap[1];
  int best_pivot_owner_rank = best_pivot_row / submatrix_rows;

  // 4. If a cross-rank swap is needed, perform the necessary communication and
  // swapping
  MPI_Request requests[2];
  MPI_Status statuses[2];

  // 4b. Setting requests to MPI_REQUEST_NULL for ranks that are not involved in
  // the communication to avoid potential issues with uninitialized requests
  requests[0] = MPI_REQUEST_NULL;
  requests[1] = MPI_REQUEST_NULL;

  if (rank == rank_owning_pivot_row) {
    // Send our current pivot row to the best pivot's owner
    MPI_Isend(&submatrix[local_pivot_row_index * matrix_size], matrix_size,
              MPI_DOUBLE, best_pivot_owner_rank, 0, MPI_COMM_WORLD,
              &requests[0]);

    // Receive the best pivot row from the best pivot's owner
    MPI_Irecv(&submatrix[local_pivot_row_index * matrix_size], matrix_size,
              MPI_DOUBLE, best_pivot_owner_rank, 1, MPI_COMM_WORLD,
              &requests[1]);
  } else if (rank == best_pivot_owner_rank) {
    // Send the best pivot row to the current pivot's owner
    int local_best_pivot_index = best_pivot_row - rank_starting_row;
    MPI_Isend(&submatrix[local_best_pivot_index * matrix_size], matrix_size,
              MPI_DOUBLE, rank_owning_pivot_row, 1, MPI_COMM_WORLD,
              &requests[0]);

    // Receive the current pivot row from the current pivot's owner
    MPI_Irecv(&submatrix[local_best_pivot_index * matrix_size], matrix_size,
              MPI_DOUBLE, rank_owning_pivot_row, 0, MPI_COMM_WORLD,
              &requests[1]);
  }

  // Wait for the non-blocking communication to complete
  MPI_Waitall(2, requests, statuses);

  free(local_pivot_candidates);
  // Only the pivot owner rank allocated memory for global_pivot_candidates
  // The rest are null, but its safe to call free on a null pointer,
  // so we can just free it on all ranks without needing an if statement
  free(global_pivot_candidates);
}

void gaussian_elimination(double *submatrix, int matrix_size, int rank,
                          int world_comm_size, int rank_starting_row,
                          int submatrix_rows, uint8_t cuda_device,
                          size_t threads_per_block) {

  double *pivot_row;
  if (!pivot_row_alloc(&pivot_row, matrix_size)) {
    MPI_Finalize();
    exit(EXIT_FAILURE);
  }

  for (int iter = 0; iter < matrix_size; iter++) {
    move_to_CPU(submatrix, submatrix_rows * matrix_size * sizeof(double));
    pivot_rows(submatrix, matrix_size, rank, world_comm_size, iter,
               rank_starting_row, submatrix_rows);

    int pivot_owner_rank = iter / submatrix_rows;
    int local_pivot_row_index = iter % submatrix_rows;

    if (rank == pivot_owner_rank) {
      // Only the owner needs to copy from submatrix into pivot_row
      move_to_CPU(pivot_row, matrix_size * sizeof(double));
      memcpy(pivot_row, &submatrix[local_pivot_row_index * matrix_size],
             matrix_size * sizeof(double));
    } else {
      // Non-owners just need pivot_row CPU-accessible to receive the Bcast
      move_to_CPU(pivot_row, matrix_size * sizeof(double));
    }

    MPI_Bcast(pivot_row, matrix_size, MPI_DOUBLE, pivot_owner_rank,
              MPI_COMM_WORLD);

    // Move pivot_row back to GPU before elimination kernel
    move_to_GPU(pivot_row, matrix_size * sizeof(double), cuda_device);
    // eliminate_submatrix handles prefetching submatrix internally

    eliminate_submatrix(submatrix, pivot_row, matrix_size, submatrix_rows, iter,
                        cuda_device, threads_per_block, rank);

    DEBUG({
      double *full_matrix = malloc(matrix_size * matrix_size * sizeof(double));
      MPI_Gather(submatrix, submatrix_rows * matrix_size, MPI_DOUBLE,
                 full_matrix, submatrix_rows * matrix_size, MPI_DOUBLE, 0,
                 MPI_COMM_WORLD);
      char output_file[255];
      sprintf(output_file, "matrix_step_%d.mat", iter + 1);
      if (rank == 0) {
        FILE *file = fopen(output_file, "wb");
        fwrite(full_matrix, sizeof(double), matrix_size * matrix_size, file);
        fclose(file);

        // Delete the matrix file from 5 iterations ago
        if (iter >= 5) {
          char old_file[255];
          sprintf(old_file, "matrix_step_%d.mat", iter - 4);
          remove(old_file);
        }
      }
      free(full_matrix);
    })
  }

  pivot_row_free(pivot_row);
}
