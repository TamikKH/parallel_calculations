#!/usr/bin/env python3
import numpy as np


def read_params(filepath="data/in.dat"):
    """Чтение N и M из файла."""
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    N = int(lines[0])
    M = int(lines[1])
    return M, N


def read_matrix(filepath="data/AData.dat", M=None, N=None):
    """Чтение матрицы A размерности M x N."""
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    A = np.array(values, dtype=np.float64).reshape(M, N)
    return A


def read_vector(filepath="data/xData.dat", N=None):
    """Чтение вектора x длины N."""
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    x = np.array(values, dtype=np.float64)
    return x


def write_result(b, filepath="Results_sequential.dat"):
    """Запись результата умножения."""
    with open(filepath, "w") as f:
        for v in b:
            f.write(f"{v}\n")


def sequential_mat_vec_mult(A, x):
    """Последовательное умножение матрицы на вектор."""
    M, N = A.shape
    b = np.zeros(M, dtype=np.float64)
    for j in range(M):
        s = 0.0
        for i in range(N):
            s += A[j, i] * x[i]
        b[j] = s
    return b


def main():
    M, N = read_params("data/in.dat")
    A = read_matrix("data/AData.dat", M, N)
    x = read_vector("data/xData.dat", N)

    b = sequential_mat_vec_mult(A, x)
    write_result(b, "Results_sequential.dat")

    print("Последовательная версия: результат сохранен в Results_sequential.dat")
    print(f"Размер матрицы: {M}x{N}")


if __name__ == "__main__":
    main()