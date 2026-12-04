import numpy as np
from Sigmoid_Mn import sigmoid,cost_function

def Gradient(x_train,y_train,w,b):

    m=x_train.shape[0]

    dj_dw=0
    dj_db=0

    for i in range(m):

        z= np.dot(w,x_train[i]) + b

        f_wb=sigmoid(z)

        difference=f_wb-y_train[i]

        dj_dw_i=difference*x_train[i]
        dj_db_i=difference

        dj_db+=dj_db_i
        dj_dw+=dj_dw_i

    dj_db=dj_db/m
    dj_dw=dj_dw/m

    return dj_db,dj_dw

def Gradient_Descend(alpha,num_of_iterations,
                     x_train,y_train):

    m=x_train.shape[0]
    w_s=0
    b_s=0

    cost_functions=[]

    for i in range(num_of_iterations):

        dj_db,dj_dw=Gradient(x_train,y_train,w_s,b_s)

        w_s=w_s - alpha * dj_dw
        b_s= b_s - alpha * dj_db

        cost_functions.append(cost_function(x_train,y_train,w_s,b_s))

        if i%500==0:
            print(cost_functions[i])

    return w_s,b_s