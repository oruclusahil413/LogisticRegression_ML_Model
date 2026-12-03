import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def DivideData(name):
    DataFrame=pd.read_csv(f"Data/{name}.csv")
    DataFrame = DataFrame.sample(frac=1, random_state=42).reset_index(drop=True)

    cnt = len(DataFrame)
    train_size = int(np.round(cnt * 0.6))
    cv_size = int(np.round(cnt * 0.2))


    train_df = DataFrame.iloc[:train_size]
    cv_df = DataFrame.iloc[train_size : train_size + cv_size]
    test_df = DataFrame.iloc[train_size + cv_size :]

    train_df = train_df.copy()
    cv_df = cv_df.copy()
    test_df = test_df.copy()

    return train_df, cv_df, test_df

def VisualiseData(train_df, cv_df, test_df):
    train_df["Split"] = "Train"
    cv_df["Split"] = "CV"
    test_df["Split"] = "Test"

    plot_df = pd.concat([train_df, cv_df, test_df])

    sns.scatterplot(data=plot_df, x="X", y="Y", hue="Split", palette="muted")
    plt.show()

def VisualiseCostFunction():
