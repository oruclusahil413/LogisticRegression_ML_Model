import numpy as np
from Sigmoid_Mn import sigmoid

def Predict(x_cv, w, b, threshold=0.5):

    z = np.dot(x_cv, w) + b
    a = sigmoid(z)

    return (a >= threshold).astype(int)

def Accuracy(y_cv_hat,y_cv):
    truth=0
    for i in range (len(y_cv_hat)):
        if y_cv_hat[i]==y_cv[i]:
            truth+=1
    return truth/len(y_cv_hat)*100