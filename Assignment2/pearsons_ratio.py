import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_correlation_heatmap(file_path):

    df = pd.read_csv(file_path)

    numeric_df = df.select_dtypes(include=["int64", "float64"])

    corr_matrix = numeric_df.corr(method="pearson")

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm"
    )

    plt.title("Pearson Correlation Heatmap (Titanic Dataset)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_correlation_heatmap("../Data/Titanic_dataset.csv")