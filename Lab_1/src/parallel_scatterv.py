#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI

def read_params(filepath="data/in.dat"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return int(lines[1]), int(lines[0]) # M, N

def read_matrix(filepath="data/AData.dat", M=None, N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64).reshape(M, N)

def read_vector(filepath="data/xData.dat", N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64)

def write_result(b, filepath="Results_parallel_scatterv.dat"):
    with open(filepath, "w") as f:
        for v in b:
            f.write(f"{v}\n")

def auxiliary_arrays_determination(M, numprocs):
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if rank == 0:
        M, N = read_params("data/in.dat")
    else:
        M = N = None

    M = comm.bcast(M, root=0)
    N = comm.bcast(N, root=0)

    rcounts_rows, displs_rows = auxiliary_arrays_determination(M, numprocs)
    local_M = int(rcounts_rows[rank])

    sendcounts_A = (rcounts_rows * N).astype(np.int32)
    displs_A = (displs_rows * N).astype(np.int32)

    if rank == 0:
        A = read_matrix("data/AData.dat", M=M, N=N)
        x = read_vector("data/xData.dat", N=N)
    else:
        A = None
        x = None

    x = comm.bcast(x, root=0)

    A_part = np.empty((local_M, N), dtype=np.float64)
    comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
                  [A_part, local_M * N, MPI.DOUBLE],
                  root=0)

    b_part = np.zeros(local_M, dtype=np.float64)
    for j in range(local_M):
        s = 0.0
        for i in range(N):
            s += A_part[j, i] * x[i]
        b_part[j] = s

    if rank == 0:
        b = np.empty(M, dtype=np.float64)
    else:
        b = None

    comm.Gatherv([b_part, local_M, MPI.DOUBLE],
                 [b, rcounts_rows, displs_rows, MPI.DOUBLE],
                 root=0)

    if rank == 0:
        write_result(b, "Results_parallel_scatterv.dat")
        print("Параллельная версия (Scatterv/Gatherv): результат сохранен в Results_parallel_scatterv.dat")

if __name__ == "__main__":
    main()