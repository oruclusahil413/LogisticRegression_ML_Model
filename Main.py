from Sigmoid_Mn import cost_function
from Training_data import SaveCsv,CreateData
from Visualiation_Model import (DivideData,VisualiseData,normalize_data,
                                VisualiseCostFunction2d,VisualiseCostFunction3d)
from Prediction import Predict,Accuracy
from Logistic_Gradient import Gradient,Gradient_Descend


# TRAINING DATA FILE
Data=CreateData()

name=input("Enter the name of the file:")
SaveCsv(name,Data)



# PANDAS MATPLOTLIB SEABORN FILE
train,cv,test=DivideData(name)

x_train = train["X"].values
y_train = train["Y"].values
x_cv = cv["X"].values
y_cv = cv["Y"].values
x_test = test["X"].values
y_test = test["Y"].values

x_train,x_cv,x_test,mean,std=normalize_data(x_train,x_cv,x_test)



VisualiseData(train,cv,test)

# SIGMOID EXECUTION FILE
print(cost_function(x_train,y_train,0.5,1))

VisualiseCostFunction2d(x_train,y_train,b=1)
VisualiseCostFunction3d(x_train,y_train)

# GRADIENT AND DESCEND

w,b=Gradient_Descend(0.01,50000,x_train,y_train)
print(w,b)

#PREDICT

y_cv_WTH_HAT=Predict(x_cv,w,b,0.5)
print(y_cv_WTH_HAT)

print(Accuracy(y_cv_WTH_HAT,y_cv))