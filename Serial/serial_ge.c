#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef uint64_t ticks;

#ifdef DEBUG
#define DEBUG(statement) statement
#else
#define DEBUG(statement)
#endif

#define POWER9

#ifdef POWER9

#define TICKS_PER_SECOND 250000000.0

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

#define TICKS_PER_SECOND 1

static __inline__ ticks getticks(void) { return 0; }

#endif

void print_matrix(double **A, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      printf("%8.3f ", A[i][j]);
    }
    printf("\n");
  }
  printf("\n");
}

double **read_file(char *file, int n) {
  int fd = open(file, O_RDONLY);
  if (fd == -1) {
    perror("Error opening file");
    return NULL;
  }

  double *buffer = malloc(n * n * sizeof(double));
  if (!buffer) {
    perror("malloc failed");
    close(fd);
    return NULL;
  }

  ssize_t expected = n * n * sizeof(double);
  ssize_t total = 0;

  while (total < expected) {
    ssize_t r = read(fd, ((char *)buffer) + total, expected - total);
    if (r <= 0) {
      perror("read failed");
      free(buffer);
      close(fd);
      return NULL;
    }
    total += r;
  }

  close(fd);

  double **matrix = calloc(n, sizeof(double *));
  for (int i = 0; i < n; i++) {
    matrix[i] = calloc(n, sizeof(double));
    for (int j = 0; j < n; j++) {
      matrix[i][j] = buffer[i * n + j];
    }
  }

  free(buffer);
  return matrix;
}

void write_matrix(double **matrix, char *filename, int n) {
  int fd = open(filename, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd == -1) {
    perror("Error opening output matrix file");
    return;
  }

  for (int i = 0; i < n; i++) {
    ssize_t w = write(fd, matrix[i], n * sizeof(double));
    if (w <= 0) {
      perror("matrix output file write failed");
      return;
    }
  }

  close(fd);
}

int main(int argc, char **argv) {
  if (argc != 4) {
    printf("Incorrect number of input parameters");
    return 0;
  }

  int n = atoi(argv[1]);
  n = 1 << n;
  char *input_filename = argv[2];
  char *output_filename = argv[3];

  ticks read_start, read_end;

  read_start = getticks();

  double **matrix = read_file(input_filename, n);

  read_end = getticks();

  printf("Read on %d x %d Matrix: %lf (s)\n", n, n,
         ((double)(read_end - read_start) / TICKS_PER_SECOND));

  DEBUG(print_matrix(matrix, n);)

  ticks compute_start, compute_end;

  compute_start = getticks();

  for (int i = 0; i < n; i++) {
    // max pivot
    int max_row = i;
    double max_pivot = fabs(matrix[i][i]);
    for (int j = i + 1; j < n; j++) {
      if (fabs(matrix[j][i]) > max_pivot) {
        max_pivot = fabs(matrix[j][i]);
        max_row = j;
      }
    }

    DEBUG(printf("Max row %d Max pivot %f\n", max_row, max_pivot);)

    // swap rows
    if (max_row != i) {
      double *temp = matrix[i];
      matrix[i] = matrix[max_row];
      matrix[max_row] = temp;
    }

    DEBUG({
      printf("Swapped\n");
      print_matrix(matrix, n);
    })

    // normalize
    double pivot = matrix[i][i];

    DEBUG({
      printf("Normalized\n");
      print_matrix(matrix, n);
    })

    // elimination step
    for (int j = i + 1; j < n; j++) {
      double factor = matrix[j][i];
      for (int k = i; k < n; k++) {
        matrix[j][k] -= factor * (matrix[i][k] / pivot);
      }
    }

    DEBUG({
      printf("Eliminated\n");
      print_matrix(matrix, n);
    })
  }

  compute_end = getticks();

  printf("Compute GE on %d x %d Matrix: %lf (s)\n", n, n,
         ((double)(compute_end - compute_start) / TICKS_PER_SECOND));

  ticks write_start, write_end;

  write_start = getticks();

  write_matrix(matrix, output_filename, n);

  write_end = getticks();

  printf("Write on %d x %d Matrix: %lf (s)\n", n, n,
         ((double)(write_end - write_start) / TICKS_PER_SECOND));

  DEBUG(print_matrix(matrix, n);)

  for (int i = 0; i < n; i++) {
    free(matrix[i]);
  }
  free(matrix);
}