import numpy as np
from mpi4py import MPI


def read_params(filepath="data/in.dat"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    N = int(lines[0])
    M = int(lines[1])
    return M, N

def read_matrix(filepath="data/AData.dat", M=None, N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    A = np.array(values, dtype=np.float64).reshape(M, N)
    return A

def read_vector(filepath="data/xData.dat", N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    x = np.array(values, dtype=np.float64)
    return x

def write_result(b, filepath="Results_parallel_dot.dat"):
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
            displs[k] = displs[k-1] + rcounts[k-1]
    return rcounts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if rank == 0:
        M, N = read_params("data/in.dat")
        A = read_matrix("data/AData.dat", M, N)
        x = read_vector("data/xData.dat", M)
    else:
        M = N = None
        A = x = None

    M = comm.bcast(M, root=0)
    N = comm.bcast(N, root=0)

    rcounts_rows, displs_rows = auxiliary_arrays_determination(M, numprocs)
    local_M = rcounts_rows[rank]

    sendcounts_A = (rcounts_rows * N).astype(np.int32)
    displs_A = (displs_rows * N).astype(np.int32)

    A_part = np.empty((local_M, N), dtype=np.float64)
    comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
                  [A_part, local_M * N, MPI.DOUBLE],
                  root=0)

    x_part = np.empty(local_M, dtype=np.float64)
    comm.Scatterv([x, rcounts_rows, displs_rows, MPI.DOUBLE],
                  [x_part, local_M, MPI.DOUBLE],
                  root=0)

    if local_M > 0:
        b_temp = np.dot(A_part.T, x_part)
    else:
        b_temp = np.zeros(N, dtype=np.float64)

    if rank == 0:
        b = np.empty(N, dtype=np.float64)
    else:
        b = None

    comm.Reduce([b_temp, N, MPI.DOUBLE],
                [b, N, MPI.DOUBLE],
                op=MPI.SUM, root=0)

    if rank == 0:
        write_result(b, "Results_parallel_dot.dat")
        # Вывод только результата (вектора) в консоль
        print(b)

if __name__ == "__main__":
    main()