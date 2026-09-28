#!/usr/bin/env python3
import sys
import time

import numpy as np
from mpi4py import MPI


def read_params(filename="data/in.dat"):
    """
    Чтение размеров матрицы из текстового файла.
    Ожидаемый формат:
    M - количество строк
    N - количество столбцов
    """
    with open(filename, "r") as f:
        M = int(f.readline().strip())
        N = int(f.readline().strip())
    return np.array(M, dtype=np.int32), np.array(N, dtype=np.int32)


def auxiliary_arrays_determination(M, numprocs):
    """
    Вычисление массивов rcounts и displs для раздачи данных
    (по строкам) через Scatterv.

    rcounts[i] – количество строк, которое получит процесс i.
    displs[i]  – смещение (в строках) начала блока в глобальном массиве.
    """
    rcounts = np.zeros(numprocs, dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)

    if numprocs == 1:
        # Один процесс – получает всё
        rcounts[0] = M
        displs[0] = 0
    else:
        # Делим M строк между (numprocs) процессами как равномерно,
        # как только возможно, оставшиеся строки распределяем по первым процессам.
        ave, res = divmod(M, numprocs)
        for i in range(numprocs):
            rcounts[i] = ave + (1 if i < res else 0)
            if i == 0:
                displs[i] = 0
            else:
                displs[i] = displs[i - 1] + rcounts[i - 1]

    return rcounts, displs


def main():
    # Инициализация MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Чтение размеров M, N (процесс 0) и их рассылка всем процессам
    M = np.array(0, dtype=np.int32) # количество строк
    N = np.array(0, dtype=np.int32) # количество столбцов

    if rank == 0:
        M, N = read_params("data/in.dat")

    # Передаём оба параметра через Bcast
    comm.Bcast([M, MPI.INT], root=0)
    comm.Bcast([N, MPI.INT], root=0)

    # Определяем, сколько строк получит каждый процесс
    rcounts, displs = auxiliary_arrays_determination(int(M), size)

    # Количество строк у текущего процесса
    local_M = rcounts[rank]

    # Чтение и рассылка матрицы A
    # Локальная часть матрицы (local_M × N)
    A_loc = np.empty((local_M, int(N)), dtype=np.float64)

    if rank == 0:
        # Считываем всю матрицу из файла
        A = np.empty((int(M), int(N)), dtype=np.float64)
        with open("data/AData.dat", "r") as f:
            for i in range(int(M)):
                # строки записаны подряд, каждый элемент в отдельной строке
                for j in range(int(N)):
                    A[i, j] = float(f.readline().strip())

        # Формируем buffer для Scatterv
        sendbuf_A = [A.ravel(),
                     rcounts * int(N), # количество элементов (строк * N)
                     displs * int(N),  # смещение в элементах
                     MPI.DOUBLE]
    else:
        sendbuf_A = None

    # Раздаём блоки матрицы
    comm.Scatterv(sendbuf_A,
                  [A_loc.ravel(), local_M * int(N), MPI.DOUBLE],
                  root=0)

    # Чтение и рассылка вектора x (длина M)
    # Локальная часть вектора (длина local_M)
    x_loc = np.empty(local_M, dtype=np.float64)

    if rank == 0:
        # Считываем весь вектор
        x = np.empty(int(M), dtype=np.float64)
        with open("data/xData.dat", "r") as f:
            for i in range(int(M)):
                x[i] = float(f.readline().strip())

        sendbuf_x = [x,
                     rcounts, # количество элементов у каждого процесса
                     displs,
                     MPI.DOUBLE]
    else:
        sendbuf_x = None

    # Раздаём блоки вектора
    comm.Scatterv(sendbuf_x,
                  [x_loc, local_M, MPI.DOUBLE],
                  root=0)

    # Параллельные вычисления
    comm.Barrier() # синхронизация перед измерением времени
    start = time.time()

    # A_loc.T имеет размер N × local_M, умножаем на x_loc (local_M)
    # результат – вектор длиной N
    b_loc = np.dot(A_loc.T, x_loc)

    # Суммируем все локальные векторы в процесс 0
    if rank == 0:
        b = np.empty(int(N), dtype=np.float64)
    else:
        b = None

    comm.Reduce([b_loc, MPI.DOUBLE],
                [b, MPI.DOUBLE],
                op=MPI.SUM,
                root=0)

    comm.Barrier()
    elapsed = time.time() - start

    # Проверка (только для процесса 0)
    if rank == 0:
        # Последовательный результат
        # Считываем полностью A и x
        b_seq = np.dot(A.T, x)

        # Сравнение
        diff_norm = np.linalg.norm(b - b_seq)
        if diff_norm < 1e-12:
            print("Проверка пройдена: параллельный и последовательный результаты совпадают.")
        else:
            print(f"Внимание! Норма разницы = {diff_norm:e}")

        print(f"Время вычисления (только умножение + редукция): {elapsed:.6f} с")

        # Записываем результат в файл
        with open("Results_parallel_atx.dat", "w") as fout:
            for i in range(int(N)):
                fout.write(f"{b[i]}\n")


if __name__ == "__main__":
    main()