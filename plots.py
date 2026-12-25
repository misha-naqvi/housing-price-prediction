import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_model_comparison(metrics_dict, save_path="AlgoGraphs/model_comparison_barplot.png"):
    """
    Plot a bar chart comparing model performances for regression (R2) and classification (Accuracy).

    Parameters:
        metrics_dict (dict): A dictionary with keys like
            'boston_knn_r2', 'boston_knn_acc', 'ames_dt_r2', etc.,
            holding the metric values.
        save_path (str): Path to save the plot image.
    """

    # Prepare DataFrame for plotting
    comparison_df = pd.DataFrame({
        "Model": [
            "Boston-KNN-Reg", "Boston-DT-Reg", "Boston-MLP-Reg",
            "Boston-KNN-Cls", "Boston-DT-Cls", "Boston-MLP-Cls",
            "Ames-KNN-Reg", "Ames-DT-Reg", "Ames-MLP-Reg",
            "Ames-KNN-Cls", "Ames-DT-Cls", "Ames-MLP-Cls"
        ],
        "Score": [
            metrics_dict.get('boston_knn_r2'),
            metrics_dict.get('boston_dt_r2'),
            metrics_dict.get('boston_mlp_r2'),
            metrics_dict.get('boston_knn_acc'),
            metrics_dict.get('boston_dt_acc'),
            metrics_dict.get('boston_mlp_acc'),
            metrics_dict.get('ames_knn_r2'),
            metrics_dict.get('ames_dt_r2'),
            metrics_dict.get('ames_mlp_r2'),
            metrics_dict.get('ames_knn_acc'),
            metrics_dict.get('ames_dt_acc'),
            metrics_dict.get('ames_mlp_acc'),
        ]
    })

    plt.figure(figsize=(12, 6))
    sns.barplot(data=comparison_df, x="Model", y="Score", palette="viridis")
    plt.title("Model Performance Comparison")
    plt.ylabel("Accuracy / R²")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
