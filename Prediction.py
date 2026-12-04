import numpy as np
from Sigmoid_Mn import sigmoid

def Predict(x_cv, w, b, threshold=0.5):

    z = np.dot(x_cv, w) + b
    a = sigmoid(z)

    return (a >= threshold).astype(int)

# def Accuracy()