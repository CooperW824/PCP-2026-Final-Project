#!/usr/bin/env python3
"""
matrix_reader.py
Usage: python matrix_reader.py <binary_file> <n> [precision]

Reads a row-major n×n array of IEEE 754 doubles and prints a formatted
table along with the matrix's infinity-norm condition number.
"""

import sys
import numpy as np
from numpy.linalg import cond, LinAlgError


def print_matrix(M: np.ndarray, prec: int) -> None:
    n = M.shape[0]

    # Format every value to find the required column width.
    fmt = f".{prec}g"
    cells = [[format(M[i, j], fmt) for j in range(n)] for i in range(n)]
    col_w = max(len(v) for row in cells for v in row)

    idx_w  = len(str(n - 1))
    cell_w = col_w + 2          # 1-space padding each side

    indent = idx_w + 4          # row-label + "  | "

    # Column headers
    header = " " * indent
    for j in range(n):
        label = str(j).center(cell_w)
        header += label
    print(header)

    # Separator
    print(" " * (indent - 1) + "+" + "-" * (n * cell_w))

    # Rows
    for i, row in enumerate(cells):
        row_str = " ".join(v.rjust(col_w) for v in row)
        print(f"{i:{idx_w}}  |  {row_str}")


def main() -> None:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <binary_file> <n> [precision]", file=sys.stderr)
        print( "  binary_file  – row-major n×n array of IEEE 754 doubles", file=sys.stderr)
        print( "  n            – matrix dimension", file=sys.stderr)
        print( "  precision    – significant digits (default: 6)", file=sys.stderr)
        sys.exit(1)

    path  = sys.argv[1]
    n     = int(sys.argv[2])
    prec  = int(sys.argv[3]) if len(sys.argv) >= 4 else 6

    if n <= 0:
        sys.exit("Error: n must be a positive integer.")
    if not (1 <= prec <= 17):
        sys.exit("Error: precision must be 1–17.")

    # ── read & validate ──────────────────────────────────────────────────────
    expected_bytes = n * n * 8
    try:
        raw = open(path, "rb").read()
    except OSError as e:
        sys.exit(f"Error opening '{path}': {e}")

    if len(raw) != expected_bytes:
        sys.exit(
            f"Error: expected {expected_bytes} bytes for a {n}×{n} matrix of "
            f"doubles, but file is {len(raw)} bytes."
        )

    M = np.frombuffer(raw, dtype=np.float64).reshape(n, n)

    # ── condition number (∞-norm) ────────────────────────────────────────────
    try:
        kappa = cond(M, p=np.inf)
        cond_str = format(kappa, f".{prec}g")
    except LinAlgError:
        cond_str = "∞  (matrix is singular)"

    # ── output ───────────────────────────────────────────────────────────────
    print(f"Matrix ({n}×{n})  –  file: {path}\n")
    print_matrix(M, prec)
    print(f"\nCondition number (∞-norm):  {cond_str}")


if __name__ == "__main__":
    main()