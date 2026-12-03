from Sigmoid_Mn import cost_function
from Training_data import SaveCsv,CreateData

Data=CreateData()
x_train=Data[0,0]
y_train=Data[0,1]

SaveCsv("1",Data)

print(cost_function(x_train,y_train,0.5,1))