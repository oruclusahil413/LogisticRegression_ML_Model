import numpy as np
import random
import os
from datetime import datetime


def CreateData():
    m=50

    x_train = np.zeros((m, 1), dtype=int)
    y_train = np.zeros((m, 1), dtype=int)


    for j in range(m):
        x = random.randint(1,1000)
        x_train[j] = x
        y_train[j] = x + random.gauss(0,15) > 50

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
