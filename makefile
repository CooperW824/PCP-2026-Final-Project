CCFLAGS = -Wall -Wextra -O3

all: build/matrix-generator.bin build/mpi-gaussian-elimination.bin

build/matrix-generator.bin: src/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin src/matrix-generator.c

build/mpi-gaussian-elimination.bin: src/mpi-gaussian-elim-serial-io.c
	mpicc $(CCFLAGS) -o build/mpi-gaussian-elimination.bin src/mpi-gaussian-elim-serial-io.c

build/matrix-previewer.bin:
	gcc $(CCFLAGS) -o build/matrix-previewer.bin src/matrix-previewer.c

build:
	mkdir -p build

clean:
	rm -rf build
	mkdir build

