# Housing Price Prediction using Machine Learning

MSc Artificial Intelligence dissertation project (Royal Holloway, University of
London, 2025) by **Misha Naqvi**.

A comparative study of four machine learning algorithms for housing price
prediction on two datasets — Boston Housing (506 records) and Ames Housing
(2,930 records) — covering both regression (predicting price) and
classification (predicting whether a house is above the median price), with a
train/validation/test methodology and systematic hyperparameter tuning.

## Algorithms

| Algorithm | Implementation |
|---|---|
| K-Nearest Neighbors (KNN) | scikit-learn |
| Decision Tree | scikit-learn |
| Neural Network (MLP) | scikit-learn |
| Kernel Ridge Regression (KRR) | **Implemented from scratch** — linear, polynomial (degrees 1–6) and RBF kernels |

## Key results (test set)

| Dataset | Best model | Test R² |
|---|---|---|
| Boston Housing | Decision Tree (depth 6) | **0.8197** |
| Ames Housing | Neural Network (128, 64, 32) | **0.8661** |

Full results, methodology and analysis are in the dissertation:
[`docs/Housing-Price-Prediction-Dissertation.pdf`](docs/Housing-Price-Prediction-Dissertation.pdf)

![Model comparison](AlgoGraphs/model_comparison_barplot.png)

## Project structure

```
main.py          Main script: loads data, runs models, saves results
models.py        KNN, Decision Tree and MLP models (regression & classification)
KRR.py           Kernel Ridge Regression implemented from scratch
utils.py         Evaluation, plotting and metric helpers
plots.py         Model comparison plots
data/            Boston and Ames housing datasets
plots/           EDA correlation heatmaps
AlgoGraphs/      Model comparison graphs and prediction visuals
krrplots/        Kernel Ridge Regression kernel/degree plots
eda_report/      EDA summary report
docs/            MSc dissertation (PDF)
```

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Requirements: Python 3.10+, pandas, NumPy, Matplotlib, Seaborn, scikit-learn.

## Evaluation

- Regression: MSE, RMSE, R²
- Classification (median-price split): Accuracy, confusion matrix
- Features normalised with MinMax scaling; hyperparameters selected on the
  validation set before final test evaluation.

## Author

Misha Naqvi — MSc Artificial Intelligence (Distinction), Royal Holloway,
University of London.
[LinkedIn](https://www.linkedin.com/in/misha-naqvi-4b8248244) ·
[GitHub](https://github.com/misha-naqvi)
