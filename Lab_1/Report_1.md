# Отчет по лабораторной работе №1
# Параллельное умножение матрицы на вектор с использованием MPI в Python

**Семестр:** 1
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Хетагуров Тамерлан Аланович

## Цель работы
Освоить базовые принципы программирования в модели передачи сообщений (Message Passing) с использованием библиотеки mpi4py для Python.
Получить практические навыки распараллеливания вычислительной задачи (умножение матрицы на вектор) на системы с распределенной памятью.

## Теоретическая часть
### Изученные концепции
- **MPI (Message Passing Interface):** стандарт для организации параллельных вычислений в системах с распределенной памятью. В таких системах каждый процессор имеет свою локальную память, и для обмена данными между процессами используется передача сообщений.

### Ключевые термины
- **Ранг:** уникальный номер процесса в коммуникаторе
- **Коммуникатор:** группа процессов, участвующих в вычислениях
- **Операции точка-точка (Send и Recv):** передача данных между двумя процессами
- **Коллективные операции (Bcast, Scatterv, Gatherv):** — взаимодействие всех процессов

## Практическая часть

### Модуль 1: Умножение матрицы на вектор

#### Задача 1: Последовательная версия
**Цель:** Реализовать последовательную версию умножения матрицы на вектор в файле src/sequential.py.

**Входные данные:**

| in.dat |
|--------|
| 5 |
| 7 |


| AData.dat |
|-----------|
| 5 |
| 4 |
| 8 |
| 2 |
| 6 |
| 5 |
| 9 |
| 4 |
| 3 |
| 5 |
| 7 |
| 4 |
| 7 |
| 5 |
| 8 |
| 5 |
| 6 |
| 5 |
| 8 |
| 3 |
| 5 |
| 2 |
| 5 |
| 8 |
| 9 |
| 5 |
| 6 |
| 4 |
| 7 |
| 5 |
| 9 |
| 6 |
| 7 |
| 4 |
| 6 |

| xData.dat |
|-----------|
| 1 |
| 2 |
| 3 |
| 4 |
| 5 |


**Код:**
```python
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
```

**Проверка:**
```bash
python src/sequential.py
```

| Results_sequential.dat |
|-----------|
| 75 |
| 72 |
| 96 |
| 79 |
| 101 |
| 82 |
| 88 |




