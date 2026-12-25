import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np

import models
import utils
import plots
from KRR import run_krr_models

# Create necessary folders
utils.create_folders(["data", "plots", "eda_report", "AlgoGraphs"])

# Load datasets
boston_url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
boston_df = pd.read_csv(boston_url)
boston_df.to_csv("data/BostonHousing.csv", index=False)

ames_df = pd.read_csv("data/AmesHousing.csv")

# Prepare Boston data
boston_X = boston_df.drop("medv", axis=1)
boston_y = boston_df["medv"]
boston_scaler = MinMaxScaler()
boston_X_scaled = boston_scaler.fit_transform(boston_X)

boston_X_train, boston_temp, boston_y_train, boston_y_temp = train_test_split(
    boston_X_scaled, boston_y, test_size=0.30, random_state=42)
boston_X_val, boston_X_test, boston_y_val, boston_y_test = train_test_split(
    boston_temp, boston_y_temp, test_size=0.5, random_state=42)

# Prepare Ames data
ames_X = ames_df.select_dtypes(include=["float64", "int64"]).drop(["SalePrice"], axis=1).dropna(axis=1)
ames_y = ames_df["SalePrice"]
ames_scaler = MinMaxScaler()
ames_X_scaled = ames_scaler.fit_transform(ames_X)

ames_X_train_val, ames_X_test, ames_y_train_val, ames_y_test = train_test_split(
    ames_X_scaled, ames_y, test_size=0.15, random_state=42)
ames_X_train, ames_X_val, ames_y_train, ames_y_val = train_test_split(
    ames_X_train_val, ames_y_train_val, test_size=0.1765, random_state=42)

# Save EDA reports and plots
plt.figure(figsize=(10, 8))
sns.heatmap(boston_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Boston Housing Feature Correlations")
plt.tight_layout()
plt.savefig("plots/boston_correlation_heatmap.png")
plt.close()

plt.figure(figsize=(12, 10))
sns.heatmap(ames_df.corr(numeric_only=True), annot=False, cmap="viridis")
plt.title("Ames Housing Feature Correlations")
plt.tight_layout()
plt.savefig("plots/ames_correlation_heatmap.png")
plt.close()

pd.DataFrame(boston_X_scaled, columns=boston_X.columns).assign(medv=boston_y).to_csv("data/Boston_cleaned.csv", index=False)
pd.DataFrame(ames_X_scaled, columns=ames_X.columns).assign(SalePrice=ames_y).to_csv("data/Ames_cleaned.csv", index=False)

utils.save_eda_report("eda_report/summary.txt", boston_df, ames_df)

print("\n[Done] Cleaned data, plots, and EDA report saved.")

# =========== Week 3: Model Training and Evaluation ===========

# Boston KNN Regression
print("\n--- KNN Regression (Boston) ---")
boston_knn_pred = models.knn_regression(boston_X_train, boston_y_train, boston_X_test)
_, _, boston_knn_r2 = utils.evaluate_regression(boston_y_test, boston_knn_pred, "KNN Regression - Boston")
utils.plot_regression(boston_y_test, boston_knn_pred, "KNN Regression - Boston", "AlgoGraphs/boston_knn_reg.png")

# Boston Decision Tree Regression
print("\n--- DT Regression (Boston) ---")
dt_model, dt_preds = models.decision_tree_regression(boston_X_train, boston_y_train, boston_X_test)
_, _, boston_dt_r2 = utils.evaluate_regression(boston_y_test, dt_preds, "Decision Tree Regression - Boston")
utils.plot_regression(boston_y_test, dt_preds, "Decision Tree Regression - Boston", "AlgoGraphs/boston_dt_reg.png")

# Boston KNN Classification
print("\n--- KNN Classification (Boston) ---")
boston_knn_cls_pred, boston_median = models.knn_classification(boston_X_train, boston_y_train, boston_X_test)
boston_y_test_bin = (boston_y_test > boston_median).astype(int)
boston_knn_acc = utils.evaluate_classification(boston_y_test_bin, boston_knn_cls_pred, "KNN Classification - Boston")
utils.plot_conf_matrix(boston_y_test_bin, boston_knn_cls_pred, "KNN Classification - Boston", "AlgoGraphs/boston_knn_cls_cm.png")

# Boston Decision Tree Classification
print("\n--- DT Classification (Boston) ---")
dt_model, dt_preds, boston_dt_acc, best_depth, acc_list = models.decision_tree_classification(
    boston_X_train, boston_y_train, boston_X_test, boston_y_test)
print(f"Best DT Depth: {best_depth} with accuracy: {boston_dt_acc:.2f}")
utils.plot_conf_matrix((boston_y_test > np.median(boston_y_train)).astype(int), dt_preds, "DT Classification - Boston", "AlgoGraphs/boston_dt_cls_cm.png")

# Boston MLP Regression
print("\n--- MLP Regression (Boston) ---")
mlp_reg_model, mlp_reg_preds = models.mlp_regression(boston_X_train, boston_y_train, boston_X_test)
_, _, boston_mlp_r2 = utils.evaluate_regression(boston_y_test, mlp_reg_preds, "MLP Regression - Boston")
utils.plot_regression(boston_y_test, mlp_reg_preds, "MLP Regression - Boston", "AlgoGraphs/boston_mlp_reg.png")

# Boston MLP Classification
print("\n--- MLP Classification (Boston) ---")
mlp_cls_model, mlp_cls_preds, boston_mlp_acc = models.mlp_classification(
    boston_X_train, boston_y_train, boston_X_test, boston_y_test)
print(f"MLP Classification Accuracy: {boston_mlp_acc:.2f}")
utils.plot_conf_matrix((boston_y_test > np.median(boston_y_train)).astype(int), mlp_cls_preds, "MLP Classification - Boston", "AlgoGraphs/boston_mlp_cls_cm.png")

# Boston KRR
print("\n--- Kernel Ridge Regression (Boston) ---")
boston_krr_results = run_krr_models(boston_X_train, boston_y_train, boston_X_test, boston_y_test, "Boston")
boston_krr_best = max(boston_krr_results.values())

print("\n[Done] Boston dataset modeling complete.")

# =========== Ames Dataset Modeling and Evaluation ===========

print("\n--- Ames Dataset Modeling and Evaluation ---")

# Ames KNN Regression
print("\n--- KNN Regression (Ames) ---")
ames_knn_pred = models.knn_regression(ames_X_train, ames_y_train, ames_X_test)
_, _, ames_knn_r2 = utils.evaluate_regression(ames_y_test, ames_knn_pred, "KNN Regression - Ames")
utils.plot_regression(ames_y_test, ames_knn_pred, "KNN Regression - Ames", "AlgoGraphs/ames_knn_reg.png")

# Ames Decision Tree Regression
print("\n--- DT Regression (Ames) ---")
dt_model_ames, dt_preds_ames = models.decision_tree_regression(ames_X_train, ames_y_train, ames_X_test)
_, _, ames_dt_r2 = utils.evaluate_regression(ames_y_test, dt_preds_ames, "Decision Tree Regression - Ames")
utils.plot_regression(ames_y_test, dt_preds_ames, "Decision Tree Regression - Ames", "AlgoGraphs/ames_dt_reg.png")

# Ames KNN Classification
print("\n--- KNN Classification (Ames) ---")
ames_knn_cls_pred, ames_median = models.knn_classification(ames_X_train, ames_y_train, ames_X_test)
ames_y_test_bin = (ames_y_test > ames_median).astype(int)
ames_knn_acc = utils.evaluate_classification(ames_y_test_bin, ames_knn_cls_pred, "KNN Classification - Ames")
utils.plot_conf_matrix(ames_y_test_bin, ames_knn_cls_pred, "KNN Classification - Ames", "AlgoGraphs/ames_knn_cls_cm.png")

# Ames Decision Tree Classification
print("\n--- DT Classification (Ames) ---")
dt_model_ames_cls, dt_preds_ames_cls, ames_dt_acc, best_depth_ames, acc_list_ames = models.decision_tree_classification(
    ames_X_train, ames_y_train, ames_X_test, ames_y_test)
print(f"Best DT Depth (Ames): {best_depth_ames} with accuracy: {ames_dt_acc:.2f}")
utils.plot_conf_matrix((ames_y_test > np.median(ames_y_train)).astype(int), dt_preds_ames_cls, "DT Classification - Ames", "AlgoGraphs/ames_dt_cls_cm.png")

# Ames MLP Regression
print("\n--- MLP Regression (Ames) ---")
mlp_reg_model_ames, mlp_reg_preds_ames = models.mlp_regression(ames_X_train, ames_y_train, ames_X_test)
_, _, ames_mlp_r2 = utils.evaluate_regression(ames_y_test, mlp_reg_preds_ames, "MLP Regression - Ames")
utils.plot_regression(ames_y_test, mlp_reg_preds_ames, "MLP Regression - Ames", "AlgoGraphs/ames_mlp_reg.png")

# Ames MLP Classification
print("\n--- MLP Classification (Ames) ---")
mlp_cls_model_ames, mlp_cls_preds_ames, ames_mlp_acc = models.mlp_classification(
    ames_X_train, ames_y_train, ames_X_test, ames_y_test)
print(f"MLP Classification Accuracy (Ames): {ames_mlp_acc:.2f}")
utils.plot_conf_matrix((ames_y_test > np.median(ames_y_train)).astype(int), mlp_cls_preds_ames, "MLP Classification - Ames", "AlgoGraphs/ames_mlp_cls_cm.png")

# Ames KRR
print("\n--- Kernel Ridge Regression (Ames) ---")
ames_krr_results = run_krr_models(ames_X_train, ames_y_train, ames_X_test, ames_y_test, "Ames")
ames_krr_best = max(ames_krr_results.values())

print("\n[Done] Ames dataset modeling complete.")

#Plots--------------------------------------------------
metrics = {
    'boston_knn_r2': boston_knn_r2,
    'boston_dt_r2': boston_dt_r2,
    'boston_mlp_r2': boston_mlp_r2,
    'boston_krr_r2': boston_krr_best,
    'boston_knn_acc': boston_knn_acc,
    'boston_dt_acc': boston_dt_acc,
    'boston_mlp_acc': boston_mlp_acc,
    'ames_knn_r2': ames_knn_r2,
    'ames_dt_r2': ames_dt_r2,
    'ames_mlp_r2': ames_mlp_r2,
    'ames_krr_r2': ames_krr_best,
    'ames_knn_acc': ames_knn_acc,
    'ames_dt_acc': ames_dt_acc,
    'ames_mlp_acc': ames_mlp_acc
}

plots.plot_model_comparison(metrics)

print("\n[Done] COMPLETED !!! .")
