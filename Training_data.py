import numpy as np
import random

m=50

x_train = np.zeros(m)
y_train = np.zeros(m)

for j in range(m):
    x_train[j] = round(random.uniform(1, 20), 3)
    y_train[j] = round(random.uniform(1000, 10000), 2)

x_train = np.sort(x_train)
y_train = np.sort(y_train)