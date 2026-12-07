import numpy as np
from mpi4py import MPI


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

    M = 1000000
    if rank == 0:
        a = np.arange(1, M + 1, dtype=np.float64)
    else:
        a = None

    M = comm.bcast(M, root=0)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    local_M = rcounts[rank]

    a_part = np.empty(local_M, dtype=np.float64)
    comm.Scatterv([a, rcounts, displs, MPI.DOUBLE],
                  [a_part, local_M, MPI.DOUBLE],
                  root=0)

    local_dot = np.dot(a_part, a_part)

    global_dot = None
    if rank == 0:
        global_dot = np.empty(1, dtype=np.float64)

    comm.Reduce([local_dot, MPI.DOUBLE],
                [global_dot, MPI.DOUBLE],
                op=MPI.SUM, root=0)

    if rank == 0:
        # Вывод только результата
        print(f"{global_dot[0]}")


if __name__ == "__main__":
    main()