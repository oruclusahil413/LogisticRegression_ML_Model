from Sigmoid_Mn import cost_function
from Training_data import SaveCsv,CreateData
from Visualiation_Model import (DivideData,VisualiseData,
                                VisualiseCostFunction2d,VisualiseCostFunction3d)

# TRAINING DATA FILE
Data=CreateData()

name=input("Enter the name of the file:")
SaveCsv(name,Data)

# PANDAS MATPLOTLIB SEABORN FILE
train,cv,test=DivideData(name)

x_train=train["X"].values
y_train=train["Y"].values

VisualiseData(train,cv,test)

# SIGMOID EXECUTION FILE
print(cost_function(x_train,y_train,0.5,1))

VisualiseCostFunction2d(x_train,y_train,b=1)
VisualiseCostFunction3d(x_train,y_train)