#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI


def read_params(filepath="data/in.dat"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return int(lines[1]), int(lines[0])  # Возвращаем M, N


def read_matrix(filepath="data/AData.dat", M=None, N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64).reshape(M, N)


def read_vector(filepath="data/xData.dat", N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64)


def write_result(b, filepath="Results_parallel_send_recv.dat"):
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

    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    local_M = int(rcounts[rank])

    if rank == 0:
        A = read_matrix("data/AData.dat", M=M, N=N)
        x = read_vector("data/xData.dat", N=N)
    else:
        A = None
        x = None

    x = comm.bcast(x, root=0)

    A_part = np.empty((local_M, N), dtype=np.float64)

    if rank == 0:
        A_part[:, :] = A[0:rcounts[0], :]
        reqs = []
        for dest in range(1, numprocs):
            row_start = int(displs[dest])
            row_count = int(rcounts[dest])
            if row_count > 0:
                reqs.append(comm.Isend(A[row_start:row_start + row_count, :].copy(), dest=dest, tag=100))
        MPI.Request.Waitall(reqs)
    else:
        if local_M > 0:
            comm.Recv(A_part, source=0, tag=100)

    b_part = np.zeros(local_M, dtype=np.float64)
    for j in range(local_M):
        s = 0.0
        for i in range(N):
            s += A_part[j, i] * x[i]
        b_part[j] = s

    if rank == 0:
        b = np.zeros(M, dtype=np.float64)
        b[0:rcounts[0]] = b_part
        for src in range(1, numprocs):
            row_start = int(displs[src])
            row_count = int(rcounts[src])
            if row_count > 0:
                buf = np.empty(row_count, dtype=np.float64)
                comm.Recv(buf, source=src, tag=200)
                b[row_start:row_start + row_count] = buf

        write_result(b, "Results_parallel_send_recv.dat")
        print("Параллельная версия (Send/Recv): результат сохранен в Results_parallel_send_recv.dat")
    else:
        if local_M > 0:
            comm.Send(b_part.copy(), dest=0, tag=200)


if __name__ == "__main__":
    main()