import numpy as np
import random
import os
from datetime import datetime


def CreateData():
    m=50

    x_train = np.zeros((m, 1), dtype=int)
    y_train = np.zeros((m, 1), dtype=int)


    for j in range(m):
        x_train[j] = random.randint(1,100)
        y_train[j] = random.randint(0,1)

    x_train = np.sort(x_train,axis=0)
    y_train = np.sort(y_train,axis=0)

    Train_Data = np.hstack((x_train, y_train))

    return Train_Data

def SaveCsv(name,Train_Data,FolderName="Data"):
        folder = os.path.join(FolderName)
        os.makedirs(folder, exist_ok=True)

        file_path = os.path.join(folder, f"{name}.csv")

        if os.path.exists(file_path):
            print(f"'{name}.csv' artıq mövcuddur, yenisi yaradılmadı.")
            return False

        np.savetxt(
            file_path,
            Train_Data,
            delimiter=",",
            fmt="%d",
            header="X,Y",
            comments=""
        )
        print("Yadda saxlanıldı:", os.path.abspath(file_path))



