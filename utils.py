# utils.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import os

def create_folders(folder_list):
    for folder in folder_list:
        os.makedirs(folder, exist_ok=True)

def evaluate_regression(y_true, y_pred, name="Model"):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2:.2f}")
    return mse, rmse, r2

def evaluate_classification(y_true, y_pred, name):
    acc = np.mean(y_true == y_pred)
    print(f"{name} - Accuracy: {acc:.2f}")
    return acc

def plot_regression(y_true, y_pred, title, filename):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, color="teal")
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    plt.title(title)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_conf_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def save_eda_report(filename, boston_df, ames_df):
    with open(filename, "w") as f:
        f.write("Boston Dataset:\n")
        f.write(str(boston_df.describe()))
        f.write("\n\nAmes Dataset:\n")
        f.write(str(ames_df.describe()))
