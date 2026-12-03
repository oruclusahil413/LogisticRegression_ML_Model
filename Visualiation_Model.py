import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
# from Sigmoid_Mn import

DataFrame=pd.read_csv("Data/03-15-10.csv")
cnt = len(DataFrame)
train_size = int(np.round(cnt * 0.6))
cv_size = int(np.round(cnt * 0.2))

train_df = DataFrame.iloc[:train_size]
cv_df = DataFrame.iloc[train_size : train_size + cv_size]
test_df = DataFrame.iloc[train_size + cv_size :]