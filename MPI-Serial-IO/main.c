/**
 * @file MPI-Serial-IO/main.c
 * @author Cooper Werner & Xenia Khusid (wernec6, khusix)@rpi.edu
 * @brief Performs Gaussian elimination on a square matrix read from a file,
 * using MPI for parallelization. The matrix is distributed across processes,
 * and the pivoting and elimination steps are performed in parallel. The final
 * result is gathered and written back to a file. File I/O is done serially by
 * rank 0, and the matrix is distributed to other ranks for processing.
 * @version 0.1
 * @date 2026-04-14
 *
 * @copyright Copyright (c) Cooper Werner & Xenia Khusid, 2026
 */

#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t ticks;

// #define POWER9
#define EPSILON 1e-8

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
                int rank_starting_row, int number_of_rows_responsible_for);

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
                          int number_of_rows_responsible_for);

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "Usage: %s <input_file> <output_file> <matrix_size>\n",
            argv[0]);
    return EXIT_FAILURE;
  }

  char *input_file = argv[1];
  char *output_file = argv[2];
  int matrix_size = 1 << atoi(argv[3]);
  MPI_Init(&argc, &argv);
  int rank, world_comm_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_comm_size);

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

  int number_of_rows_responsible_for = matrix_size / world_comm_size;
  int rank_starting_row = rank * number_of_rows_responsible_for;

  // Submatrix stores pointers to rows of the original matrix that this process
  // is responsible for
  double *submatrix =
      malloc(number_of_rows_responsible_for * matrix_size * sizeof(double));

  if (submatrix == NULL) {
    fprintf(stderr, "Memory allocation failed\n");
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  // Rank 0 reads the full matrix from the file and scatters it to all processes
  double *full_matrix = NULL;
  if (rank == 0) {
    full_matrix = malloc(matrix_size * matrix_size * sizeof(double));
    if (full_matrix == NULL) {
      fprintf(stderr, "Memory allocation failed\n");
      free(submatrix);
      MPI_Finalize();
      return EXIT_FAILURE;
    }

    FILE *file = fopen(input_file, "rb");
    if (file == NULL) {
      fprintf(stderr, "Error opening file: %s\n", input_file);
      free(full_matrix);
      free(submatrix);
      MPI_Finalize();
      return EXIT_FAILURE;
    }
    fread(full_matrix, sizeof(double), matrix_size * matrix_size, file);
    fclose(file);
  }

  // Scatter the full matrix to all processes
  MPI_Scatter(full_matrix, number_of_rows_responsible_for * matrix_size,
              MPI_DOUBLE, submatrix,
              number_of_rows_responsible_for * matrix_size, MPI_DOUBLE, 0,
              MPI_COMM_WORLD);

  matrix_read_end = getticks();

  if (rank == 0) {
    printf("Read & Distribute %d x %d Matrix across %d processes: %lf(s) \n",
           matrix_size, matrix_size, world_comm_size,
           ((double)(matrix_read_end - matrix_read_start) / TICKS_PER_SECOND));
  }

  gaussian_elimination_start = getticks();

  gaussian_elimination(submatrix, matrix_size, rank, world_comm_size,
                       rank_starting_row, number_of_rows_responsible_for);

  gaussian_elimination_end = getticks();

  if (rank == 0) {
    printf("Gaussian Elimination across %d processes: %lf(s) \n",
           world_comm_size,
           ((double)(gaussian_elimination_end - gaussian_elimination_start) /
            TICKS_PER_SECOND));
  }

  matrix_write_start = getticks();

  MPI_Gather(submatrix, number_of_rows_responsible_for * matrix_size,
             MPI_DOUBLE, full_matrix,
             number_of_rows_responsible_for * matrix_size, MPI_DOUBLE, 0,
             MPI_COMM_WORLD);

  if (rank == 0) {
    FILE *file = fopen(output_file, "wb");
    if (file == NULL) {
      fprintf(stderr, "Error opening file: %s\n", output_file);
      free(full_matrix);
      free(submatrix);
      MPI_Finalize();
      return EXIT_FAILURE;
    }
    fwrite(full_matrix, sizeof(double), matrix_size * matrix_size, file);
    fclose(file);
  }

  matrix_write_end = getticks();

  if (rank == 0) {
    printf(
        "Gather & Write %d x %d Matrix from %d processes: %lf(s) \n",
        matrix_size, matrix_size, world_comm_size,
        ((double)(matrix_write_end - matrix_write_start) / TICKS_PER_SECOND));
  }

  // This cleanup is technically only necessary on rank 0 since it's the only
  // one that allocated memory for full_matrix, but it's safe to free a null
  // pointer, so we can just free it on all ranks without needing an if
  // statement
  free(full_matrix);
  free(submatrix);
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
                int rank_starting_row, int number_of_rows_responsible_for) {
  int rank_owning_pivot_row = current_iter_num / number_of_rows_responsible_for;
  int local_pivot_row_index = current_iter_num % number_of_rows_responsible_for;

  // 1. Each rank should find its pivot candidate for the current iteration
  // (the largest absolute value in the current column among the rows it is
  // responsible for)
  double *local_pivot_candidates =
      malloc(sizeof(double) * number_of_rows_responsible_for);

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

  for (int i = rank_starting_row;
       i < rank_starting_row + number_of_rows_responsible_for; i++) {
    if (i >= current_iter_num) {
      local_pivot_candidates[i - rank_starting_row] = fabs(
          submatrix[(i - rank_starting_row) * matrix_size + current_iter_num]);
    } else {
      local_pivot_candidates[i - rank_starting_row] = 0.0;
    }
  }

  // 2. Use MPI to gather the pivot candidates from all ranks and determine the
  // global pivot row

  MPI_Gather(local_pivot_candidates, number_of_rows_responsible_for, MPI_DOUBLE,
             global_pivot_candidates, number_of_rows_responsible_for,
             MPI_DOUBLE, rank_owning_pivot_row, MPI_COMM_WORLD);

  int best_pivot = -1;
  int rows_to_swap[2] = {-1, -1};
  if (rank == rank_owning_pivot_row) {
    double max_pivot_value = -1.0;
    // Argmax over the global pivot candidates to find the best pivot row
    for (int i = 0; i < matrix_size; i++) {
      if (global_pivot_candidates[i] > max_pivot_value) {
        max_pivot_value = global_pivot_candidates[i];
        best_pivot = i;
      }
    }

    if (best_pivot >= rank_starting_row &&
        best_pivot < rank_starting_row + number_of_rows_responsible_for) {
      // The best pivot row is in the same rank, so we can just swap locally
      int local_best_pivot_index = best_pivot - rank_starting_row;
      if (local_best_pivot_index != local_pivot_row_index) {
        // Swap the local pivot row with the best pivot row in memory
        memswap(&submatrix[local_best_pivot_index * matrix_size],
                &submatrix[local_pivot_row_index * matrix_size],
                matrix_size * sizeof(double));
      }
    } else if (best_pivot != rank_owning_pivot_row) {
      // The best pivot row is in a different rank, so we need to swap
      // across ranks. We will send our current pivot row to the best pivot's
      // owner and receive the best pivot row from them.
      rows_to_swap[0] = local_pivot_row_index;
      rows_to_swap[1] = best_pivot;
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

  best_pivot = rows_to_swap[1];
  int best_pivot_owner_rank = best_pivot / number_of_rows_responsible_for;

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
    int local_best_pivot_index = best_pivot - rank_starting_row;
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
                          int number_of_rows_responsible_for) {
  double *pivot_row = (double *)malloc(matrix_size * sizeof(double));
  if (pivot_row == NULL) {
    fprintf(stderr, "Memory allocation failed\n");
    MPI_Finalize();
    exit(EXIT_FAILURE);
  }

  for (int iter = 0; iter < matrix_size; iter++) {
    pivot_rows(submatrix, matrix_size, rank, world_comm_size, iter,
               rank_starting_row, number_of_rows_responsible_for);

    // The pivot lives at matrix[iter * matrix_size + iter]
    // We need to identify which process owns the pivot row and broadcast the
    // pivot row to all processes, then perform the elimination step on the
    // submatrices
    int pivot_owner_rank = iter / number_of_rows_responsible_for;
    int local_pivot_row_index = iter % number_of_rows_responsible_for;
    if (rank == pivot_owner_rank) {
      memcpy(pivot_row, &submatrix[local_pivot_row_index * matrix_size],
             matrix_size * sizeof(double));
    }

    // Broadcast the normalized pivot row to all processes
    MPI_Bcast(pivot_row, matrix_size, MPI_DOUBLE, pivot_owner_rank,
              MPI_COMM_WORLD);

    // Perform elimination on the submatrix
    for (int i = 0; i < number_of_rows_responsible_for; i++) {
      int global_row_index = rank_starting_row + i;
      double pivot_denominator = pivot_row[iter];
      if (global_row_index > iter) {
        double factor = submatrix[i * matrix_size + iter];
        for (int j = iter; j < matrix_size; j++) {
          submatrix[i * matrix_size + j] -=
              factor * (pivot_row[j] / pivot_denominator);
          if (fabs(submatrix[i * matrix_size + j]) < EPSILON) {
            submatrix[i * matrix_size + j] = 0;
          }
        }
      }
    }

#ifdef DEBUG
    double *full_matrix = malloc(matrix_size * matrix_size * sizeof(double));
    MPI_Gather(submatrix, number_of_rows_responsible_for * matrix_size,
               MPI_DOUBLE, full_matrix,
               number_of_rows_responsible_for * matrix_size, MPI_DOUBLE, 0,
               MPI_COMM_WORLD);

    char output_file[255];
    sprintf(output_file, "matrix_step_%d.mat", iter + 1);

    if (rank == 0) {
      FILE *file = fopen(output_file, "wb");
      fwrite(full_matrix, sizeof(double), matrix_size * matrix_size, file);
      fclose(file);
    }
#endif
  }

  free(pivot_row);
}
