/**
 * @file matrix-generator.c
 * @author Cooper Werner & Xenia Khusid (wernec6, khusix)@rpi.edu
 * @brief Generates a square matrix of random double values between 0 and 100,
 * and writes it to a file.
 * @version 0.1
 * @date 2026-04-14
 *
 * @copyright Copyright Cooper Werner & Xenia Khusid (c) 2026
 *
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define MAX_RANDOM_VALUE 10000.0
#define MIN_RANDOM_VALUE -10000.0

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
            "Invalid number of command-line arguments. Usage: %s "
            "./path-to-matrix-file <num_rows>",
            argv[0]);
    return EXIT_FAILURE;
  }

  char *filepath = argv[1];
  int num_rows = 1 << atoi(argv[2]); // 2^n rows and columns
  int fd = open(filepath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd == -1) {
    fprintf(stderr, "Error opening file: %s\n", filepath);
    return EXIT_FAILURE;
  }

  double *matrix = malloc(num_rows * num_rows * sizeof(double));

  if (matrix == NULL) {
    fprintf(stderr, "Memory allocation failed\n");
    close(fd);
    return EXIT_FAILURE;
  }

  srand(time(NULL));
  for (int i = 0; i < num_rows; i++) {
    for (int j = 0; j < num_rows; j++) {
      int value = rand();
      double normalized_value = (double)value / RAND_MAX;
      double matrix_value =
          MIN_RANDOM_VALUE +
          normalized_value * (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE);
      matrix[i * num_rows + j] = matrix_value;
    }
  }

  // Write has a max of 2GB so we need to divide the matrix in to 8 chunks
  for (int i = 0; i < 8; i++) {
    int bytes_written =
        write(fd, matrix + (i * ((num_rows * num_rows) / 8)), (num_rows * num_rows * sizeof(double)) / 8);
    if (bytes_written == -1) {
      fprintf(stderr, "Error writing to file: %s\n", filepath);
      close(fd);
      free(matrix);
      return EXIT_FAILURE;
    }
  }

  close(fd);
  free(matrix);
  return EXIT_SUCCESS;
}
