#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/types.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <filename> <n>\n", argv[0]);
        return 1;
    }

    char *filename = argv[1];
    int n = 1 << atoi(argv[2]);

    if (n <= 0) {
        fprintf(stderr, "Invalid n\n");
        return 1;
    }

    int fd = open(filename, O_RDONLY);
    if (fd == -1) {
        perror("Error opening file");
        return 1;
    }

    // Compute offset to last row
    off_t offset = (off_t)(n - 1) * n * sizeof(double);

    if (lseek(fd, offset, SEEK_SET) == (off_t)-1) {
        perror("lseek failed");
        close(fd);
        return 1;
    }

    double *row = malloc(n * sizeof(double));
    if (!row) {
        perror("malloc failed");
        close(fd);
        return 1;
    }

    ssize_t bytes_to_read = n * sizeof(double);
    ssize_t r = read(fd, row, bytes_to_read);
    if (r != bytes_to_read) {
        perror("read failed");
        free(row);
        close(fd);
        return 1;
    }

    // Print last row
    for (int i = 0; i < n; i++) {
        printf("%lf ", row[i]);
    }
    printf("\n");

    free(row);
    close(fd);
    return 0;
}