CCFLAGS = -Wall -Wextra -O3

all: build/matrix-generator.bin

build/matrix-generator.bin: src/matrix-generator.c
	gcc $(CCFLAGS) -o build/matrix-generator.bin src/matrix-generator.c

clean:
	rm -rf build
	mkdir build

