#!/usr/bin/env python3

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    with open("data/in.dat", "r") as f:
        parts = f.read().split()
        M, N = int(parts[0]), int(parts[1])

    A = np.loadtxt("data/AData.dat", dtype=np.float64)
    A = A.reshape((M, N), order="C")

    x = np.loadtxt("data/xData.dat", dtype=np.float64).reshape((M,))
else:
    M = N = None
    A = x = None

M, N = comm.bcast((M, N), root=0)

base = M // size
rem  = M % size

rcounts_m = np.array([base + (1 if i < rem else 0) for i in range(size)], dtype=np.int32)

displs_m = np.zeros(size, dtype=np.int32)
if size > 1:
    displs_m[1:] = np.cumsum(rcounts_m)[:-1]

rcounts_A = (rcounts_m * N).astype(np.int32)
displs_A  = (displs_m  * N).astype(np.int32)

local_M = int(rcounts_m[rank])

A_part = np.empty((local_M, N), dtype=np.float64)
if local_M > 0:
    comm.Scatterv([A, rcounts_A, displs_A, MPI.DOUBLE],
                  [A_part, local_M * N, MPI.DOUBLE], root=0)

x_part = np.empty(local_M, dtype=np.float64)
comm.Scatterv([x, rcounts_m, displs_m, MPI.DOUBLE],
              [x_part, local_M, MPI.DOUBLE], root=0)

comm.Barrier()
t0 = MPI.Wtime()
if local_M > 0:
    b_temp = A_part.T @ x_part   # вектор длины N
else:
    b_temp = np.zeros(N, dtype=np.float64)
t_local = MPI.Wtime() - t0

if rank == 0:
    b = np.empty(N, dtype=np.float64)
else:
    b = np.empty(0, dtype=np.float64)

comm.Barrier()
t0 = MPI.Wtime()
comm.Reduce([b_temp, N, MPI.DOUBLE],
            [b if rank == 0 else None, N, MPI.DOUBLE],
            op=MPI.SUM, root=0)
t_reduce = MPI.Wtime() - t0

if rank == 0:
    t0 = MPI.Wtime()
    b_seq = A.T @ x
    t_seq = MPI.Wtime() - t0

    err = float(np.max(np.abs(b_seq - b)))
    scale = float(np.max(np.abs(b_seq))) if np.max(np.abs(b_seq)) != 0 else 1.0
    ok = (err / scale) < 1e-10

    print(f"b = A.T @ x, A={M}x{N}, процессов={size}")
    print(f"Блоки строк rcounts_m : {rcounts_m.tolist()}")
    print(f"Локальное время (max): {t_local:.6e} c")
    print(f"Время Reduce         : {t_reduce:.6e} c")
    print(f"Последовательное время: {t_seq:.6e} c")
    print(f"Макс. абс. ошибка    : {err:.3e}")
    print(f"Относит. ошибка      : {err/scale:.3e}")
    print(f"Первые 5 элементов b: {b[:5]}")
    print(f"Первые 5 элем. b_seq: {b_seq[:5]}")
    print(f"Проверка: {'OK' if ok else 'FAIL'}")