#!/usr/bin/env python3
from mpi4py import MPI
import numpy as np
import sys

def make_counts_displs(M, size):
    """
    Возвращает два массива: rcounts (сколько элементов получает каждый процесс)
    и displs (смещение (в элементах) начала блока для процесса)
    Сеансы распределяются почти поровну, а первые (M % size)
    процессов получают по одному элементу больше
    """
    base = M // size # минимум элементов у каждого процесса
    extra = M % size # сколько процессов получит +1 элемент

    rcounts = np.array([base + 1 if rank < extra else base for rank in range(size)],
                       dtype='i')
    # Смещения считаем в элементах, а не в байтах – MPI будет переводить.
    displs = np.empty(size, dtype='i')
    displs[0] = 0
    for i in range(1, size):
        displs[i] = displs[i-1] + rcounts[i-1]

    return rcounts, displs


def main():
    # Инициализация MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Параметры задачи
    if rank == 0:
        if len(sys.argv) > 1:
            try:
                M = int(sys.argv[1])
                if M <= 0:
                    raise ValueError
            except ValueError:
                print("Usage: mpiexec -n <proc> python parallel_dot.py [M>0]")
                sys.exit(1)
        else:
            M = 20 # примерный размер, если пользователь не указал
    else:
        M = None # другие процессы пока ничего не знают

    # Рассылаем значение M всем процессам
    M = comm.bcast(M, root=0)

    # Генерация данных (только процесс 0)
    if rank == 0:
        a = np.arange(1, M + 1, dtype='float64')   # [1, 2, … , M]
    else:
        a = None

    # Подготовка rcounts / displs и Scatterv
    rcounts, displs = make_counts_displs(M, size)

    # Выделяем буфер получателя под необходимое число элементов
    local_n = rcounts[rank]
    a_local = np.empty(local_n, dtype='float64')

    # Scatterv работает с «сырыми» буферами
    comm.Scatterv([a, rcounts, displs, MPI.DOUBLE], # sendbuf передаёт только на root
                  [a_local, MPI.DOUBLE], # recvbuf передаёт на всех
                  root=0)

    # Локальное вычисление скалярного произведения части вектора на себя
    local_dot = np.dot(a_local, a_local)   # скаляр для своей части

    # Глобальная редукция
    # Вариант 1 – Reduce - результат только на rank 0
    global_dot_reduce = np.empty(1, dtype='float64')
    comm.Reduce([local_dot, MPI.DOUBLE],
                [global_dot_reduce, MPI.DOUBLE],
                op=MPI.SUM,
                root=0)

    # Вариант 2 – Allreduce - результат одинаковый на всех процессах
    global_dot_allreduce = np.empty(1, dtype='float64')
    comm.Allreduce([local_dot, MPI.DOUBLE],
                   [global_dot_allreduce, MPI.DOUBLE],
                   op=MPI.SUM)

    # Проверка правильности (только процесс 0 делает последовательный расчёт)
    if rank == 0:
        # Последовательный способ вычисления:
        sequential = np.dot(a, a)

        print(f"Размер вектора M = {M}")
        print(f"Последовательный a*a = {sequential}")

        print(f"Reduce (только rank 0) = {global_dot_reduce[0]}")
        print(f"Allreduce (все ранги) = {global_dot_allreduce[0]}")

        # Сравним
        eps = 1e-12
        ok_reduce = abs(sequential - global_dot_reduce[0]) < eps
        ok_allreduce = abs(sequential - global_dot_allreduce[0])< eps

        print(f"Reduce корректен? {'ДА' if ok_reduce else 'НЕТ'}")
        print(f"Allreduce корректен? {'ДА' if ok_allreduce else 'НЕТ'}")
    else:
        pass


if __name__ == "__main__":
    main()