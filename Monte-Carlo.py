import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import time

matplotlib.rcParams['toolbar'] = 'None'

def estimate_pi(n_samples):
    x = np.random.random(n_samples)
    y = np.random.random(n_samples)
    distances = x ** 2 + y ** 2
    inside_circle = np.sum(distances <= 1.0)
    pi_estimate = 4.0 * inside_circle / n_samples
    return pi_estimate

def estimate_integral(n_samples):
    x = np.random.random(n_samples)
    return np.mean(x ** 2)

def analyze_convergence():
    sizes = [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
    results_pi = []
    results_int = []
    true_pi = np.pi
    true_int = 1 / 3

    print(f"{'N точек':<12} | {'Оценка π':<14} | {'Погрешность':<14} | {'Интеграл':<12} | {'Время (мс)':<10}")

    for n in sizes:
        start_time = time.time()
        pi_est = estimate_pi(n)
        int_est = estimate_integral(n)
        end_time = time.time()

        err_pi = abs(pi_est - true_pi)
        results_pi.append(err_pi)
        results_int.append(abs(int_est - true_int))

        print(
            f"{n:<12,} | {pi_est:<14.6f} | {err_pi:<14.6f} | {int_est:<12.6f} | {(end_time - start_time) * 1000:<10.2f}")

    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))
    plt.loglog(sizes, results_pi, label='Ошибка оценки π', marker='o', linewidth=2, markersize=8)
    plt.loglog(sizes, results_int, label='Ошибка интеграла', marker='s', linewidth=2, markersize=8)
    plt.xlabel('Количество итераций (N)', fontsize=11)
    plt.ylabel('Абсолютная погрешность', fontsize=11)
    plt.title('Сходимость метода Монте-Карло', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, frameon=True)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    analyze_convergence()