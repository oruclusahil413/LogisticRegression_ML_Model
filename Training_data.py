import numpy as np
import random

m=50

x_train = np.zeros(m)
y_train = np.zeros(m)

for j in range(m):
    x_train[j] = round(random.uniform(1, 20), 3)
    y_train[j] = round(random.uniform(0, 1), 2)
    if y_train[j] > 0.5:
        y_train[j] = 1
    else:
        y_train[j] = 0

x_train = np.sort(x_train)
y_train = np.sort(y_train)

print(x_train)
print(y_train)
