# krr.py
import numpy as np
from numpy.linalg import inv
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

def linear_kernel(X1, X2):
    return np.dot(X1, X2.T)

def polynomial_kernel(X1, X2, degree):
    return (1 + np.dot(X1, X2.T)) ** degree

def rbf_kernel(X1, X2, sigma=1.0):
    X1_sq = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
    X2_sq = np.sum(X2 ** 2, axis=1).reshape(1, -1)
    dist_sq = X1_sq + X2_sq - 2 * np.dot(X1, X2.T)
    return np.exp(-dist_sq / (2 * sigma ** 2))

def train_and_evaluate_krr(X_train, y_train, X_test, y_test, kernel_func, kernel_name, dataset_name, alpha=1e-2):
    K_train = kernel_func(X_train, X_train)
    alpha_vec = inv(K_train + alpha * np.eye(len(K_train))) @ y_train
    K_test = kernel_func(X_test, X_train)
    y_pred = K_test @ alpha_vec
    r2 = r2_score(y_test, y_pred)
    print(f"[{dataset_name}] Kernel: {kernel_name} -> R2: {r2:.4f}")
    return r2

def run_krr_models(X_train, y_train, X_test, y_test, name):
    results = {}

    # Linear kernel
    r2_linear = train_and_evaluate_krr(X_train, y_train, X_test, y_test, linear_kernel, "Linear", name)
    results["Linear"] = r2_linear

    # Polynomial kernels
    poly_r2s = []
    for degree in range(1, 7):
        def poly_kernel(x1, x2): return polynomial_kernel(x1, x2, degree)
        r2_poly = train_and_evaluate_krr(X_train, y_train, X_test, y_test, poly_kernel, f"Poly{degree}", name)
        results[f"Poly{degree}"] = r2_poly
        poly_r2s.append((degree, r2_poly))

    # RBF kernel
    r2_rbf = train_and_evaluate_krr(X_train, y_train, X_test, y_test, rbf_kernel, "RBF", name)
    results["RBF"] = r2_rbf

    # === Polynomial Degree Comparison Plot ===
    degrees, scores = zip(*poly_r2s)
    plt.figure(figsize=(8, 5))
    plt.plot(degrees, scores, marker='o', color='green', linestyle='--')
    plt.title(f"KRR Polynomial Degree Comparison - {name}")
    plt.xlabel("Polynomial Degree (d)")
    plt.ylabel("R² Score")
    plt.xticks(degrees)
    plt.ylim(0, 1.1)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"AlgoGraphs/{name.lower()}_krr_poly_comparison.png")
    plt.close()

    return results
