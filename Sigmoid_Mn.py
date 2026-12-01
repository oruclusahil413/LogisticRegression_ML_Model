import numpy as np
from Training_data import x_train, y_train

def sigmoid(z):

    exp=np.exp(-z)

    sigmoided= 1 / (1 + exp)
    return sigmoided


def cost_function(x_train,y_train,w,b):

    m = x_train.shape[0]
    cost = 0.0

    for i in range(m):

        z_i = np.dot(x_train[i], w) + b
        f_wb_i = sigmoid(z_i)
        np.clip(f_wb_i, 1e-15, 1 - 1e-15)
        cost += -y_train[i] * np.log(f_wb_i) - (1 - y_train[i]) * np.log(1 - f_wb_i)

    cost = cost / m
    return cost

print(cost_function(x_train,y_train,0.5,1))