#include <stdio.h>
#include <stdlib.h>
#include <math.h>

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

void print_matrix(float** A, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n + 1; j++) {
      printf("%8.3f ", A[i][j]);
    }
    printf("\n");
  }
  printf("\n");
}

// TODO fix, this is for testing
float** read_file(char* file, int n) {
  FILE *fptr;
  fptr = fopen(file, "r");
  if (fptr == NULL) {
    printf("Error opening file");
    return NULL;
  }

  float** matrix = calloc(n, sizeof(float*));
  for (int i = 0; i < n; i++) {
    matrix[i] = calloc(n+1, sizeof(float));
    for (int j = 0; j < n+1; j++) {
      fscanf(fptr, "%f", &matrix[i][j]);
    }
  }

  fclose(fptr);
  return matrix;
}


int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Incorrect number of input parameters");
    return 0;
  }

  int n = atoi(argv[1]);
  char* filename = argv[2];
  float **matrix = read_file(filename, n);

  print_matrix(matrix, n);
  //ticks start = getticks();

  for (int i = 0; i < n; i++) {
    // max pivot
    int max_row = i;
    float max_pivot = fabs(matrix[i][i]);
    for (int j = i+1; j < n; j++) {
      if (fabs(matrix[j][i]) > max_pivot) {
        max_pivot = fabs(matrix[j][i]);
        max_row = j;
      }
    }

    printf("Max row %d Max pivot %f\n", max_row, max_pivot);

    // swap rows
    if (max_row != i) {
      float* temp = matrix[i];
      matrix[i] = matrix[max_row];
      matrix[max_row] = temp;
    }

    printf("Swapped\n");
    print_matrix(matrix, n);

    // normalize
    float pivot = matrix[i][i];
    for (int j = i; j < n + 1; j++) {
      matrix[i][j] /= pivot;
    }

    printf("Normalized\n");
    print_matrix(matrix, n);

    // elimination step
    for (int j = i+1; j < n; j++) {
      float factor = matrix[j][i];
      for (int k = i; k < n+1; k++) {
        printf("before %f \n", matrix[j][k]);
        matrix[j][k] -= factor * matrix[i][k];
        printf("after %f (with %f and pivot %f)\n", matrix[j][k], matrix[j][i], matrix[i][k]);
      }
    }

    printf("Eliminated\n");
    print_matrix(matrix, n);
  }

  //ticks finish = getticks();
  //printf("Total time for Serial Gaussian Elimination is %lf seconds\n", (double)(finish - start) / TICKS_PER_SECOND);
  print_matrix(matrix, n);
  
  for (int i = 0; i < n; i++) {
    free(matrix[i]);
  }
  free(matrix);
}