import numpy as np
import matplotlib.pyplot as plt
import time


def estimate_pi(n_samples):
    x = np.random.random(n_samples)
    y = np.random.random(n_samples)
    inside_circle = np.sum(x ** 2 + y ** 2 <= 1.0)
    pi_estimate = 4.0 * inside_circle / n_samples
    return pi_estimate


def monte_carlo_integral(func, a, b, n_samples, batch_mode=False):

    start_time = time.perf_counter()

    # Порог для переключения на пакетный режим
    BATCH_SIZE = 1_000_000

    if not batch_mode or n_samples <= BATCH_SIZE:
        x = np.random.uniform(a, b, n_samples)
        y = func(x)
        integral_estimate = (b - a) * np.mean(y)
        variance = np.var(y, ddof=1)  # Дисперсия выборки
    else:
        total_sum = 0.0
        total_sum_sq = 0.0
        n_processed = 0

        while n_processed < n_samples:
            current_batch = min(BATCH_SIZE, n_samples - n_processed)
            x = np.random.uniform(a, b, current_batch)
            y = func(x)
            total_sum += np.sum(y)
            total_sum_sq += np.sum(y ** 2)
            n_processed += current_batch

        mean_y = total_sum / n_samples
        mean_y_sq = total_sum_sq / n_samples
        variance = (mean_y_sq - mean_y ** 2) * (n_samples / (n_samples - 1))
        integral_estimate = (b - a) * mean_y

    elapsed_time = (time.perf_counter() - start_time) * 1000  # в мс
    return integral_estimate, variance, elapsed_time


def true_pi_value():
    return np.pi


def true_integral_x2(a=0, b=1):
    return (b ** 3 - a ** 3) / 3


def analyze_pi_convergence():
    print("\n--- Анализ сходимости для числа π ---")
    sizes = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7]
    true_pi = true_pi_value()

    print(f"{'N итераций':<12} | {'Оценка π':<12} | {'Абс. погрешность':<16} | {'Отн. погрешность, %':<18}")
    print("-" * 70)

    for n in sizes:
        pi_est = estimate_pi(n)
        abs_err = abs(pi_est - true_pi)
        rel_err = (abs_err / true_pi) * 100
        print(f"{n:<12,} | {pi_est:<12.6f} | {abs_err:<16.6f} | {rel_err:<18.6f}")


def interactive_integral_calculation():
    print("\n--- Вычисление определенного интеграла ---")
    func_str = input("Введите функцию от x (используйте x, np.sin, np.exp и т.д.): ")
    try:
        test_func = lambda x_val: eval(func_str, {"x": x_val, "np": np})
        test_val = test_func(np.array([0.5]))
    except Exception as e:
        print(f"Ошибка при разборе функции: {e}")
        return

    try:
        a = float(input("Введите нижний предел a: "))
        b = float(input("Введите верхний предел b: "))
        n = int(input("Введите количество итераций N (>0): "))
        if n <= 0:
            print("Количество итераций должно быть положительным.")
            return
    except ValueError:
        print("Ошибка ввода числовых данных.")
        return

    print(f"\nВычисление интеграла от '{func_str}' на [{a}, {b}] с N={n}...")

    use_batch = n > 5_000_000
    integral_est, variance, elapsed_ms = monte_carlo_integral(test_func, a, b, n, batch_mode=use_batch)

    print(f"\nРезультат (Монте-Карло): {integral_est:.8f}")
    print(f"Дисперсия: {variance:.6f}")
    print(f"СКО: {np.sqrt(variance):.6f}")
    print(f"Время выполнения: {elapsed_ms:.2f} мс")
    print(f"Режим: {'Пакетный' if use_batch else 'Обычный'}")


def analyze_general_convergence():
    print("\n--- Анализ сходимости метода ---")
    func_str = input("Введите функцию от x для анализа: ")

    try:
        test_func = lambda x_val: eval(func_str, {"x": x_val, "np": np})
        test_val = test_func(np.array([0.5]))
    except Exception as e:
        print(f"Ошибка в функции: {e}")
        return

    try:
        a = float(input("Введите a: "))
        b = float(input("Введите b: "))
    except ValueError:
        print("Ошибка ввода границ.")
        return

    sizes = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7]

    print("\nАнализ сходимости (точное значение неизвестно, смотрим на изменение):")
    print(f"{'N':<12} | {'Оценка':<12} | {'Ср. кв. откл. (σ)':<16} | {'Время, мс':<10}")
    print("-" * 60)

    prev_estimate = None
    for n in sizes:
        use_batch = n > 5_000_000
        est, var, elapsed = monte_carlo_integral(test_func, a, b, n, batch_mode=use_batch)
        print(f"{n:<12,} | {est:<12.6f} | {np.sqrt(var):<16.6f} | {elapsed:<10.2f}")

def main():
    while True:
        print("\n" + "=" * 50)
        print("     МЕТОД МОНТЕ-КАРЛО: ИНТЕРАКТИВНОЕ ИССЛЕДОВАНИЕ")
        print("=" * 50)
        print("1. Оценка числа π (демонстрация сходимости)")
        print("2. Вычислить интеграл от пользовательской функции")
        print("3. Исследовать сходимость метода для своей функции")
        print("0. Выход")
        print("-" * 50)

        choice = input("Выберите пункт меню: ")

        if choice == '1':
            analyze_pi_convergence()
        elif choice == '2':
            interactive_integral_calculation()
        elif choice == '3':
            analyze_general_convergence()
        elif choice == '0':
            print("Выход из программы.")
            break
        else:
            print("Неверный ввод. Пожалуйста, выберите 0, 1, 2 или 3.")

        input("\nНажмите Enter, чтобы продолжить...")


if __name__ == "__main__":
    main()
