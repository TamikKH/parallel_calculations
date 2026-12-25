#!/usr/bin/env python3

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

M = 1000000

base  = M // size
rem   = M % size
rcounts = np.array([base + (1 if i < rem else 0) for i in range(size)], dtype=np.int32)
displs  = np.zeros(size, dtype=np.int32)
if size > 1:
    displs[1:] = np.cumsum(rcounts)[:-1]

if rank == 0:
    a = np.arange(1, M + 1, dtype=np.float64)
    # Последовательная верификация и её время
    t0 = MPI.Wtime()
    seq_dot = float(np.dot(a, a))
    t_seq = MPI.Wtime() - t0
else:
    a = np.empty(0, dtype=np.float64)   # на не-root буфер игнорируется MPI
    seq_dot = None
    t_seq = None

local_M = int(rcounts[rank])
a_part  = np.empty(local_M, dtype=np.float64)

comm.Barrier()
t0 = MPI.Wtime()
comm.Scatterv([a, rcounts, displs, MPI.DOUBLE],
              [a_part, local_M, MPI.DOUBLE], root=0)
t_scatter = MPI.Wtime() - t0

comm.Barrier()
t0 = MPI.Wtime()
local_dot = float(np.dot(a_part, a_part))
t_local = MPI.Wtime() - t0

comm.Barrier()
t0 = MPI.Wtime()
par_reduce = comm.reduce(local_dot, op=MPI.SUM, root=0)
t_reduce = MPI.Wtime() - t0

comm.Barrier()
t0 = MPI.Wtime()
par_allreduce = comm.allreduce(local_dot, op=MPI.SUM)
t_allreduce = MPI.Wtime() - t0

if rank == 0:
    err_red  = abs(seq_dot - par_reduce)
    err_all  = abs(seq_dot - par_allreduce)
    denom    = abs(seq_dot) if seq_dot != 0 else 1.0
    ok = (err_red / denom < 1e-12) and (err_all / denom < 1e-12)

    print(f"M={M}, процессов={size} ")
    print(f"Блоки rcounts: {rcounts.tolist()}")
    print(f"Последовательный результат : {seq_dot:.15e}  (t = {t_seq:.6e} c)")
    print(f"MPI.Reduce  (вариант А)    : {par_reduce:.15e}  (t = {t_reduce:.6e} c)")
    print(f"MPI.Allreduce (вариант Б)  : {par_allreduce:.15e}  (t = {t_allreduce:.6e} c)")
    print(f"Абс. погрешность Reduce    : {err_red:.3e}")
    print(f"Отн. погрешность Reduce    : {err_red/denom:.3e}")
    print(f"Абс. погрешность Allreduce : {err_all:.3e}")
    print(f"Локальное время (max): ~{t_local:.6e} c, Scatter: ~{t_scatter:.6e} c")
    print(f"Проверка: {'OK' if ok else 'FAIL'}")