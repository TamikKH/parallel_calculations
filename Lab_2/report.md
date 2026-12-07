# Отчет по лабораторной работе №2
# Коллективные операции MPI. Скалярное произведение и умножение транспонированной матрицы на вектор

## Сведения о студенте
**Дата:** [2004-10-28]
**Семестр:** 9
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Горчаков Роман Владимирович

## Сведения о процессоре
**Название:** 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz (2.50 GHz)
**Количество ядер и потоков:** 4 ядра и 8 потоков
**ОЗУ:** 16.0 Гигабайт

## Цель работы
Закрепить навыки работы с коллективными операциями MPI (`Scatter`, `Gather`, `Reduce`, `Allreduce`).
Реализовать параллельные алгоритмы для вычисления скалярного произведения векторов и умножения транспонированной матрицы на вектор.
Подготовить компоненты для реализации метода сопряженных градиентов.

## Теоретическая часть
- **Скалярное произведение:** Распараллеливается путем разбиения векторов на блоки, вычисления частичных скалярных произведений на каждом процессе и последующего суммирования этих частичных результатов с помощью операции `MPI.SUM` в функциях `Reduce` или `Allreduce`.
- **Умножение транспонированной матрицы на вектор:** Требует согласованного разбиения исходной матрицы `A` и вектора `x`. Каждый процесс умножает транспонированный свой блок матрицы `A_part.T` на свой блок вектора `x_part`. Результатом этой операции является вектор длины `N` на каждом процессе. Эти вектора затем поэлементно суммируются across всех процессов с помощью `MPI.Reduce` с операцией `MPI.SUM`.

## Практическая часть

### Задача 1: Параллельное вычисление скалярного произведения
**Цель:** Написать программу на Python с использованием `mpi4py`, которая вычисляет скалярное произведение двух одинаковых векторов (например, `a * a`).

**Код:**
```python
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
    # 1. Инициализация MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Чтение/генерация данных (только на rank == 0)
    if rank == 0:
        # Если параметры не заданы – берём небольшие примерные размеры
        # и заполняем матрицу/вектор случайными числами.
        if len(sys.argv) >= 3:
            try:
                M = int(sys.argv[1])
                N = int(sys.argv[2])
                if M <= 0 or N <= 0:
                    raise ValueError
            except ValueError:
                print(
                    "Usage: mpiexec -n <proc> python parallel_atx.py M (>0) N (>0)"
                )
                sys.exit(1)
        else:
            M, N = 20, 10 # размеры по умолчанию

        # Генерация тестовых данных
        A = np.random.random((M, N)).astype('float64')
        x = np.random.random(M).astype('float64')
    else:
        M = N = None
        A = None
        x = None

    # Распространение размеров M и N
    M = comm.bcast(M, root=0)
    N = comm.bcast(N, root=0)

    # Подготовка счётчиков и рассчёт локального количества строк
    rows_counts, rows_displs = make_counts_displs(M, size) # в строках
    local_M = rows_counts[rank] # строк у текущего процесса

    # Выделяем буферы под получаемую часть матрицы и вектора
    A_local = np.empty((local_M, N), dtype='float64')
    x_local = np.empty(local_M, dtype='float64')

    # Scatterv матрицы A
    comm.Scatterv(
        [A,
         rows_counts * N, # количество элементов (не строк!)
         rows_displs * N,
         MPI.DOUBLE],
        [A_local, MPI.DOUBLE],
        root=0
    )

    # Scatterv вектора x (по тем же блокам строк)
    comm.Scatterv(
        [x,
         rows_counts,
         rows_displs,
         MPI.DOUBLE],
        [x_local, MPI.DOUBLE],
        root=0
    )

    # Локальное умножение:  b_tmp = A_local.T @ x_local
    b_tmp = np.dot(A_local.T, x_local)    # размер (N,)

    # Сокращаем (reduce) по сумме всех b_tmp → b (только на rank 0)
    if rank == 0:
        b = np.empty(N, dtype='float64')
    else:
        b = None

    comm.Reduce(
        [b_tmp, MPI.DOUBLE],
        [b, MPI.DOUBLE],
        op=MPI.SUM,
        root=0
    )

    # Проверка (только на rank 0)
    if rank == 0:
        b_seq = A.T @ x # «правильный» результат
        diff = np.linalg.norm(b_seq - b)
        eps = 1e-12

        print(f"Размеры:  M = {M},  N = {N}")
        print(f"||b_seq - b_parallel||_2 = {diff:e}")
        print("Параллельный результат корректен?" +
              ("  ДА" if diff < eps else "  НЕТ"))


if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/parallel_dot.py
```

**Результаты:**
```bash
Размер вектора M = 20
Последовательный a*a = 2870.0
Reduce (только rank 0) = 2870.0
Allreduce (все ранги) = 2870.0
Reduce корректен? ДА
Allreduce корректен? ДА
```

#### Задача 2: Параллельное умножение транспонированной матрицы на вектор
**Цель:** Написать программу, которая вычисляет `b = A.T @ x`, где `A` – матрица размера `M x N`, `x` – вектор длины `M`.

**Код:**

```python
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
    M = np.array(0, dtype=np.int32)  # количество строк
    N = np.array(0, dtype=np.int32)  # количество столбцов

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
                     rcounts * int(N),  # количество элементов (строк * N)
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
                     rcounts,  # количество элементов у каждого процесса
                     displs,
                     MPI.DOUBLE]
    else:
        sendbuf_x = None

    # Раздаём блоки вектора
    comm.Scatterv(sendbuf_x,
                  [x_loc, local_M, MPI.DOUBLE],
                  root=0)

    # Параллельные вычисления
    comm.Barrier()  # синхронизация перед измерением времени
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
        with open("Results_parallel_dot.dat", "w") as fout:
            for i in range(int(N)):
                fout.write(f"{b[i]}\n")


if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/parallel_atx.py
```

**Результаты:**
```bash
Проверка пройдена: параллельный и последовательный результаты совпадают.
Время вычисления (только умножение + редукция): 0.000000 с
```

## Результаты выполнения

### Сводная таблица результатов
| Задача | Статус | Ключевые наблюдения |
|--------|--------|--------|---------------------|
| 1 | ✅ Выполнено | Реализована и работает Часть 1 с использованием `MPI.Reduce` |
| 2 | ✅ Выполнено | В Части 2 корректно используется `MPI.Scatterv` для распределения `A` и `x` и `MPI.Reduce` для сбора результата |