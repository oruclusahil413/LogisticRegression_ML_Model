import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from Sigmoid_Mn import cost_function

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

def normalize_data(x_train, x_cv, x_test):
    x_mean = np.mean(x_train)
    x_std = np.std(x_train)
    x_train_norm = (x_train - x_mean) / x_std
    x_cv_norm = (x_cv - x_mean) / x_std
    x_test_norm = (x_test - x_mean) / x_std
    return x_train_norm, x_cv_norm, x_test_norm, x_mean, x_std

def VisualiseData(train_df, cv_df, test_df):
    train_df["Split"] = "Train"
    cv_df["Split"] = "CV"
    test_df["Split"] = "Test"

    plot_df = pd.concat([train_df, cv_df, test_df])

    sns.scatterplot(data=plot_df, x="X", y="Y", hue="Split", palette="muted")
    plt.show()

def VisualiseCostFunction2d(x_train, y_train,b=1,num_of_iter=200):
    array=np.linspace(-2,2,num_of_iter)
    cost=np.zeros(len(array))
    for index,i in enumerate(array):
        cost[index]=cost_function(x_train,y_train,i,b)
    sns.lineplot(x=array, y=cost)
    plt.show()

def VisualiseCostFunction3d(x_train, y_train, num_of_iter=60):
    array_w = np.linspace(-0.5, 0.5, num_of_iter)
    array_b = np.linspace(-20, 5, num_of_iter)
    W, B = np.meshgrid(array_w, array_b)
    cost = np.zeros_like(W)
    for i in range(num_of_iter):
        for j in range(num_of_iter):
            cost[i, j] = cost_function(x_train, y_train, W[i, j], B[i, j])
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(W, B, cost, cmap="viridis", alpha=0.9)
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_zlabel("Cost")
    plt.show()
